#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LINUX RELEASE SETS ON GITHUB'S FREE RUNNERS (2026-09-27): the `github`
build backend of `pixi run release` (tools/release.py --build-backend github,
opt-in) and the planner its workflow calls.

    python3 tools/release_github_build.py run --commit <40-hex> --arch sm_89 --out DIR
    python3 tools/release_github_build.py run ... --run-id N      attach to a dispatched run
    python3 tools/release_github_build.py plan --src SRC --sets 'sm_89 gfx942' --shards 6   (the workflow)
    python3 tools/release_github_build.py job-map ...                                       (the workflow)
    python3 tools/release_github_build.py layout --commit C [--planner]    merged | per-binding
    python3 tools/release_github_build.py run --commit C --host --host-donor <leg>/release-build/build --out DIR
    python3 tools/release_github_build.py estimate [--sets 'sm_89 sm_80 gfx942 host'] [--modes identical]

WHAT RUNS WHERE. .github/workflows/release-linux-build.yml (workflow_dispatch
only) builds one or more sets on ubuntu-24.04 runners (4 vCPU, 16 GB): a plan
job splits each set's ~76 builds into SHARDS matrix jobs balanced by measured
compile time, each shard compiles its slice inside the CPU build box's pinned
image (rocm/dev-ubuntu-22.04 by digest, the same image, path and route as
tools/release_linux_build.sh, so every binding's cache key is that route's),
and one assemble job per set runs the unchanged release route over the shards'
archives (tools/gha_release_box.sh). Its artifact `release-<vendor>-<arch>` is
the tree a build leg writes, <vendor>-<arch>/release-build/ with
build/build-provenance.json, plus GHA/ (every job's timings, memory, cache
outcomes and uploads).

`run` (the Mac, detached by release.py as a build leg): mint the binding-cache
URL map, dispatch the workflow for the frozen commit, poll the run, download
the artifact into the leg layout release.py reads (leg_layout "github", the
cpu-box layout), verify the tree against its proof, promote the cache uploads,
and exit 0 only for a verified tree. A failure names the job.

THE MERGED LAYOUT, ONE COMPILE PER JOB (2026-10-26; Andrew: compiling never
uses paid rentals, GitHub's free runners build programmatically). A source
whose bindings/linux/merged_layout.py says merged builds ONE compile per
merged group of bindings/merged_groups.json (each directory set -- the
identical tier, the host set, the fast tier when the release modes name it --
holds several groups since 0.8.59, so each compile fits a free runner). A
merged compile is one `mojo build` of one root:
Mojo has no separate compilation of the members into objects that link into
the same bytes, so a merged file cannot be split across jobs without becoming
a different artifact. `plan` therefore gives every merged compile of a set its
OWN shard job (each job holds exactly one compile, built by the unchanged
cpu-box route in the same image, path, flags and compiler worker count, so the
bytes and cache keys are the cpu-box route's), and sizes each job's swap from
UNIT_PEAK_GIB: a compile whose recorded peak exceeds the runner's 15 GiB gets a
swapfile on the runner's scratch disk (the workflow's Swap step), up to
SWAP_MAX_GIB; beyond that the plan refuses with unit_refusal(). The release
modes (MOJOLEARN_RELEASE_MODES, the workflow's `modes`) choose the tiers, as
on the cpu box (tools/release_linux_build.sh exports them to the box).

THE HOST PRODUCER. `host` in the workflow's `sets` adds one job that runs the
SOURCE's tools/release_host_build.py build (the retained-composition host
producer, plan RETAINED_DEVICE_HOST_COMPOSITION_20261025 (git history)) in the same
image at /root/mojolearn from a git checkout of the commit, its donor runtime
build either this run's first assembled device set or a retained device leg
the Mac uploads to R2 and passes as ONE presigned GET (`host_donor_url`, read
from the event file and masked, never interpolated; its sha256 in
`host_donor_sha256`). Its artifact `host-build` is the producer's output
directory, which tools/retained_release_composition.py --host-build takes.

THE CACHE. With a map_url the binding cache is R2 (below). Without one, each
shard restores its hot directory from actions/cache (key rlb1-<arch>-<unit>-
<commit>, falling back to the newest entry of the same <arch>-<unit>): an
archive is named by its bincache content key and placed only after its key,
fields and every file's sha256 verify, so a stale archive is never used, only
skipped. The job saves back only the archives its own builds used or made.
gfx942 bytes are frozen by R2, not by a GitHub cache: with a map_url the
GitHub cache is neither read nor written.

THE BINDING CACHE WITHOUT A SECRET. R2 credentials never leave this Mac. The
Mac lists the cache partition and presigns a GET for every object and a PUT
for each job's disjoint inbox slots (tools/bincache.py plan_lines, the same map
tools/bincache_leg.sh stages over ssh), uploads that map to R2 as one object
and passes ONE presigned GET of it, valid MAP_HOURS, as the workflow input
map_url. The workflow never interpolates it: each job reads it from the event
file, masks it, fetches the map into a 0600 file outside every artifact, and
keeps only its own PUT slots. After the run the Mac deletes the map object and
promotes an inbox upload only when the object in R2 hashes to the archive the
job itself recorded (GHA/bincache/hot_sha256.tsv), so a leaked slot URL cannot
plant bytes under a key. A key holds one content: bincache promote refuses an
upload whose key already holds other files (BINCACHE CONFLICT, both sha256),
and only the HOST_GROUPS_OWNER leg promotes the vendor-neutral host groups
that every leg compiles under one key. gfx942 codegen is not reproducible from a cold cache,
so the AMD set refuses to build without the cache unless --allow-cold-amd.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

WORKFLOW = "release-linux-build.yml"
#: The CPU build box's image (tools/release_linux_build.sh IMAGE; a test holds them equal).
IMAGE = "rocm/dev-ubuntu-22.04@sha256:a3850e6638c6c390436ef1aacd72fd1359af36083ac823d5136818206998c484"
#: The image the cache keys name. The GitHub jobs run this very image by
#: digest, CPU only, at /root/mojolearn, through the same route, so their keys
#: are the RunPod CPU box's and they read (and freeze) the same partition; the
#: runner that built an archive is its manifest's `builder`, never a key field.
IMAGE_DECL = "runpod-cpu:" + IMAGE
#: sm_80 is the PTX slot of mojolearn-nvidia (gpu_plugins.PTX_ARCH), built by the
#: same route; release061_remote_build.sh gives it the ptx code format
#: (Andrew 2026-10-10: PTX is a normal target; no flag).
#: gfx950 (MI350X/MI355X) is the opt-in AMD set (release_reuse.OPTIONAL_LINUX_SETS): the same route as gfx942,
#: dispatched only when a measurement build names it; no workflow default carries it.
ARCHS = {"sm_90a": "cuda", "sm_89": "cuda", "sm_80": "cuda", "gfx942": "hip", "gfx950": "hip"}
#: THE ONE LEG WHOSE VENDOR-NEUTRAL HOST GROUPS GO TO THE BINDING CACHE
#: (2026-11-05, finding 3 of the 0.8.66 release handoff, deleted 2026-12-04, in git history). Every leg
#: compiles the host groups under ONE key (no GPU input is keyed), and the hip
#: leg's _mojolearn_native_series_host.so came out with other bytes than the
#: cuda legs': one key, two contents, the last promote winning. Only this
#: leg's host-group archives are promoted (promote); the other legs read them
#: from the cache when it has them (a hit: the same bytes) and otherwise
#: compile their own copy for their own tree, which is never offered to the
#: cache. bincache.py promote refuses any key that already holds other bytes,
#: so a stray upload can never replace the owner's. sm_89 is the leg host
#: composition already takes the host bytes from.
HOST_GROUPS_OWNER = "sm_89"
#: Upload slots each job (a shard, or the assemble job) may PUT into.
SLOTS_PER_JOB = 80
MAP_HOURS = 8
MAP_PREFIX = "bincache/gha-maps"
#: Where `run --host-donor` stages a retained donor build for one run (deleted after).
DONOR_PREFIX = "bincache/gha-donors"
#: tools/release_linux_build.sh's route overlay (a test holds them equal).
OVERLAY = ("tools/release061_remote_build.sh", "tools/cpu_build_guard.py", "tools/release_linux_cpu_box.sh",
           "tools/bincache.py", "tools/release_modes.py")
#: Files whose committed bytes the runners use; a dirty one refuses the dispatch.
ROUTE_FILES = OVERLAY + ("tools/gha_release_box.sh", "tools/release_github_build.py",
                         ".github/workflows/" + WORKFLOW)
#: runpod_cpu_leg.sh make_source's exclusions: the shipped tree is the same file list.
SOURCE_EXCLUDES = (":!bench/results", ":!verification/records", ":!checks/native_tests/fixtures/mamba", ":!bench/oracle_*", ":!bench/minentropy_oracle.txt")
#: Measured seconds per build: 0.8.24's cold cuda/sm_89 builds on GitHub's 4 vCPU
#: runners, two at a time (run 36318515173); only the shard balance reads them.
WEIGHTS = {
    "fast:build_gbdt.sh": 206, "identical:build_byte_lm.sh": 202, "identical:build_gbdt.sh": 182,
    "identical:build_metrics.sh": 132, "fast:build_metrics.sh": 130,
    "fast:build.sh": 95, "fast:build_estimators.sh": 87, "identical:build_transformer.sh": 87,
    "identical:build_mixture.sh": 85, "identical:build_mamba.sh": 82, "identical:build_hdbscan.sh": 80,
    "identical:build_gp.sh": 79, "identical:build.sh": 76, "fast:build_hdbscan.sh": 75,
    "identical:build_estimators.sh": 74, "fast:build_kernel_methods.sh": 73,
    "identical:build_training.sh": 73, "identical:build_kernel_methods.sh": 69,
    "identical:build_gbdt_host.sh": 65, "identical:build_solver.sh": 59, "fast:build_gp.sh": 55,
    "fast:build_mixture.sh": 55, "identical:build_linalg.sh": 55, "identical:build_ivf.sh": 53,
    "identical:build_svm.sh": 51, "fast:build_ivf.sh": 46, "fast:build_linalg.sh": 46,
    "fast:build_svm.sh": 42, "identical:build_rf.sh": 41,
    "identical:build_trees.sh": 41, "fast:build_trees.sh": 38,
    "fast:build_rf.sh": 36, "fast:build_solver.sh": 34, "identical:build_mamba_host.sh": 34,
    "identical:build_metrics_host.sh": 32, "identical:build_core_host.sh": 30,
    "identical:build_embedding.sh": 30, "fast:build_arima.sh": 27, "fast:build_resample.sh": 26,
    "identical:build_arima.sh": 26, "identical:build_neural_host.sh": 26, "identical:build_resample.sh": 25,
    "identical:build_byte_lm_host.sh": 24, "identical:build_estimators_host.sh": 24,
    "identical:build_tsa.sh": 24, "fast:build_tsa.sh": 21, "identical:build_trees_host.sh": 20,
    "identical:build_gp_host.sh": 19, "identical:build_rf_host.sh": 19,
    "identical:build_tokenizer_host.sh": 18, "identical:build_training_host.sh": 17,
    "identical:build_svm_host.sh": 16, "identical:build_kernel_methods_host.sh": 15,
    "identical:build_forecast_host.sh": 14, "identical:build_hdbscan_host.sh": 14,
    "identical:build_hdbscan_infer_host.sh": 14, "identical:build_transformer_host.sh": 14,
    "identical:build_forest_host.sh": 13, "identical:build_gp_infer_host.sh": 13,
    "identical:build_ivf_search_host.sh": 13, "identical:build_linalg_host.sh": 13,
    "identical:build_preprocessing.sh": 13, "fast:build_preprocessing.sh": 12,
    "identical:build_arima_host.sh": 12, "identical:build_ivf_host.sh": 12,
    "identical:build_mixture_host.sh": 12, "identical:build_mixture_infer_host.sh": 11,
    "identical:build_preprocessing_host.sh": 10, "identical:build_resample_host.sh": 10,
    "identical:build_tsa_host.sh": 10, "identical:build_embedding_infer_host.sh": 9,
    "identical:build_solver_host.sh": 9, "identical:build_embedding_host.sh": 7,
}
DEFAULT_GPU_WEIGHT, DEFAULT_HOST_WEIGHT = 100, 20
GH = os.environ.get("MOJOLEARN_GH", "gh")


def say(msg):
    print(f"[{dt.datetime.now().strftime('%H:%M:%S')} gha-build] {msg}", flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def partition():
    """bincache_leg.sh's partition for the CPU box: <device arch>/<image slug>."""
    return "none/" + re.sub(r"[^A-Za-z0-9._-]", "-", IMAGE_DECL)[:100]


# ---------------------------------------------------------------- the plan (on a runner)
#: GitHub's free ubuntu-24.04 runner for a public repository: 4 vCPU, 16 GB
#: (15 GiB usable); the org has no larger runners.
FREE_RUNNER = "4 vCPU, 15 GB"
RUNNER_RAM_GIB = 15
#: The largest swapfile a job may add. The hosted image keeps its scratch disk
#: at /mnt (~70 GB free; the image's own 4 GB swapfile lives there); the Swap
#: step takes the larger of /mnt and / and caps the file at that disk's free
#: space less SWAP_DISK_RESERVE_GIB, recording what it made (GHA/swap.txt).
SWAP_MAX_GIB = 56
SWAP_DISK_RESERVE_GIB = 4
#: Headroom over a recorded peak before swap is sized: 20%, as
#: tools/development_build.py PEAK_HEADROOM["passed"].
PEAK_HEADROOM = 1.2
#: THE PLANNING PEAK OF ONE MERGED COMPILE, GiB: the LARGEST RSS recorded for
#: it on any box, so swap is never sized from the smallest. Unused swap costs
#: nothing; a compile killed for memory costs the run.
#: WHOLE_DIR_PEAK_GIB below is what ONE compile of a whole directory set
#: recorded before the 0.8.59 split (one group per directory):
#:   identical, cuda  0.8.57 cpu box (c00c4d800, 2 compiler workers): sm_89
#:                    48.59, sm_80 48.12 (the set's build-group peak, guard);
#:                    2026-10-26 one sm_89 identical set ~17 GB
#:   identical, hip   0.8.57 cpu box gfx942 47.87 (8 workers); 2026-10-26 ~39 GB
#:   fast             DO MI325X 2026-10-20, 36.6 GB (2 workers)
#:   host             GitHub run 40272710760 (2026-10-26, source 78af017e2, the
#:                    host producer, 2 workers): SIGKILLed by the kernel at the
#:                    free runner's 16.0 GB cgroup peak after 1123 s, so its peak
#:                    is ABOVE 15 GiB (a lower bound only); planned at the
#:                    identical tier's 48 until a run with swap records it.
#:                    Run 40275379578 (same source, 43 GiB swap on /mnt):
#:                    built in 5275 s, RAM cgroup at the runner's 15.98 GB
#:                    the whole time (the swap use was not sampled then; the
#:                    sampler records memory.swap.current since).
#:                    Older: DO MI325X 2026-10-20, 6.9 GB.
#:                    The 46-member host compile then passed 40 GB (0.8.59
#:                    run 40319501896, sm_89 host shard, > 5700 s on swap).
WHOLE_DIR_PEAK_GIB = {
    ("identical", "cuda"): 49, ("identical", "hip"): 48,
    ("fast", "cuda"): 37, ("fast", "hip"): 37,
    ("host", "cuda"): 48, ("host", "hip"): 48,
}
#: THE PLANNING PEAK PER MERGED GROUP (0.8.59 split), GiB, keyed
#: (tier, group stem, vendor). Initial estimates came from the
#: directory's whole-set peak above times the group's share of its members'
#: own peaks (per-member development builds, one group per member,
#: ~/mojolearn-evidence/dev-cache-mac/peaks 2026-10-26; the whole host set's
#: members sum to 40.5 GB there, matching the >40 GB merged host compile),
#: rounded up:
#:   device  _mojolearn_native 15.27 of 58.45 GB (identical; fast 56.02, no
#:           byte LM), _trees 14.52, _sequence 15.20 with the byte LM (12.77
#:           without), _cluster 13.46
#:   host    _mojolearn_native_host 8.77 of 40.51, _tokenizer_host 7.06,
#:           _neural_host 7.95, _forest_host 8.66, _x_host 8.07
#: Each shard records its own peak (GHA/memory.txt): raise a row when a run
#: records more, never lower one below a recorded value. A group not named
#: here (a stem bindings/merged_groups.json gained by splitting a group, as the
#: 2026-11-04 host split did: _mojolearn_native_classical_host and
#: _mojolearn_native_series_host left _mojolearn_native_host and
#: _mojolearn_native_tokenizer_host) plans at the largest row of its tier and
#: vendor: a split only removes members, so the largest measured group bounds
#: it, and its first build records its own peak (docs/build/HOT_GROUPS.md).
#: A tier with no row at all plans at its directory's whole-set peak.
UNIT_PEAK_GIB = {
    ("identical", "_mojolearn_native", "cuda"): 13, ("identical", "_mojolearn_native", "hip"): 13,
    ("identical", "_mojolearn_native_trees", "cuda"): 13, ("identical", "_mojolearn_native_trees", "hip"): 12,
    ("identical", "_mojolearn_native_sequence", "cuda"): 13, ("identical", "_mojolearn_native_sequence", "hip"): 13,
    ("identical", "_mojolearn_native_cluster", "cuda"): 12, ("identical", "_mojolearn_native_cluster", "hip"): 12,
    ("fast", "_mojolearn_native", "cuda"): 11, ("fast", "_mojolearn_native", "hip"): 11,
    ("fast", "_mojolearn_native_trees", "cuda"): 10, ("fast", "_mojolearn_native_trees", "hip"): 10,
    ("fast", "_mojolearn_native_sequence", "cuda"): 9, ("fast", "_mojolearn_native_sequence", "hip"): 9,
    ("fast", "_mojolearn_native_cluster", "cuda"): 9, ("fast", "_mojolearn_native_cluster", "hip"): 9,
    # Run 40340886439 at 216d04c7c (2026-10-26): cgroup peaks 13.24 GiB
    # and 9.28 GiB respectively (process RSS 12.90 / 9.02). Rounded up;
    # AMD run 40340885959: host / tokenizer / x_host cgroup peaks
    # 12.88 / 9.25 / 10.37 GiB. Retained in codex-takeover-0859/
    # gha-40340886439.log, gha-40340885959.log and their memory summaries.
    ("host", "_mojolearn_native_host", "cuda"): 14, ("host", "_mojolearn_native_host", "hip"): 13,
    # Run 41364664603 at 40c11f7bc (2026-11-02): the tokenizer host group (it now carries the RF
    # notice path) was stopped by the memory guard at 15 GiB with no swap; sized like native_host.
    ("host", "_mojolearn_native_tokenizer_host", "cuda"): 14, ("host", "_mojolearn_native_tokenizer_host", "hip"): 14,
    ("host", "_mojolearn_native_neural_host", "cuda"): 10, ("host", "_mojolearn_native_neural_host", "hip"): 10,
    ("host", "_mojolearn_native_forest_host", "cuda"): 11, ("host", "_mojolearn_native_forest_host", "hip"): 11,
    ("host", "_mojolearn_native_x_host", "cuda"): 10, ("host", "_mojolearn_native_x_host", "hip"): 11,
    # 2026-11-07 host split (docs/build/HOT_GROUPS.md section 6): each new
    # group starts at its parent's row (the classical groups at
    # _mojolearn_native_host's, which held the classical member until
    # 2026-11-04; the tokenizer groups at the tokenizer's; the orchestration
    # group at x_host's). A split only removes members, so the parent bounds
    # it; the first build records each group's own peak, and its row is set
    # from that measurement.
    ("host", "_mojolearn_native_classical_host", "cuda"): 14, ("host", "_mojolearn_native_classical_host", "hip"): 13,
    ("host", "_mojolearn_native_classical_trees_host", "cuda"): 14, ("host", "_mojolearn_native_classical_trees_host", "hip"): 13,
    # lane host-split-1 (2026-11-28, docs/build/HOT_GROUPS.md section 8): the composition host starts at the trees
    # host group's row (it compiles what that group compiled before the split, plus IterativeImputer and RFE); it has
    # no RECORDED_UNIT_PEAK_GIB row, so it gets a runner of its own until its first build records a peak.
    ("host", "_mojolearn_native_composition_host", "cuda"): 14, ("host", "_mojolearn_native_composition_host", "hip"): 13,
    ("host", "_mojolearn_native_classical_family_host", "cuda"): 14, ("host", "_mojolearn_native_classical_family_host", "hip"): 13,
    # lane family-host-split-1 (2026-11-28, docs/build/HOT_GROUPS.md section 9): the cluster, metrics and linalg
    # runtime hosts start at the family host group's row (each compiles a subset of what that group compiled before
    # the split); none has a RECORDED_UNIT_PEAK_GIB row, so each gets a runner of its own until a build records its peak.
    ("host", "_mojolearn_native_classical_cluster_host", "cuda"): 14, ("host", "_mojolearn_native_classical_cluster_host", "hip"): 13,
    ("host", "_mojolearn_native_classical_metrics_host", "cuda"): 14, ("host", "_mojolearn_native_classical_metrics_host", "hip"): 13,
    ("host", "_mojolearn_native_classical_linalg_host", "cuda"): 14, ("host", "_mojolearn_native_classical_linalg_host", "hip"): 13,
    ("host", "_mojolearn_native_classical_prep_host", "cuda"): 14, ("host", "_mojolearn_native_classical_prep_host", "hip"): 13,
    ("host", "_mojolearn_native_classical_decomp_host", "cuda"): 14, ("host", "_mojolearn_native_classical_decomp_host", "hip"): 13,
    ("host", "_mojolearn_native_catalog_host", "cuda"): 14, ("host", "_mojolearn_native_catalog_host", "hip"): 14,
    ("host", "_mojolearn_native_xseq_host", "cuda"): 14, ("host", "_mojolearn_native_xseq_host", "hip"): 14,
    ("host", "_mojolearn_native_byte_trainer_host", "cuda"): 14, ("host", "_mojolearn_native_byte_trainer_host", "hip"): 14,
    ("host", "_mojolearn_native_parallel_host", "cuda"): 14, ("host", "_mojolearn_native_parallel_host", "hip"): 14,
    ("host", "_mojolearn_native_neural_doors_host", "cuda"): 14, ("host", "_mojolearn_native_neural_doors_host", "hip"): 14,
    ("host", "_mojolearn_native_orchestration_host", "cuda"): 10, ("host", "_mojolearn_native_orchestration_host", "hip"): 11,
    # 2026-11-28 family regroup (docs/build/HOT_GROUPS.md section 7; one release family per merged file): each new
    # group is a SUBSET of the group it left and starts at that group's row, which bounds it; the first build
    # records its own peak. The groups that kept a stem kept their rows (they only lost members).
    ("identical", "_mojolearn_native_linear", "cuda"): 13, ("identical", "_mojolearn_native_linear", "hip"): 13,
    ("fast", "_mojolearn_native_linear", "cuda"): 11, ("fast", "_mojolearn_native_linear", "hip"): 11,
    ("identical", "_mojolearn_native_prep", "cuda"): 13, ("identical", "_mojolearn_native_prep", "hip"): 13,
    ("fast", "_mojolearn_native_prep", "cuda"): 11, ("fast", "_mojolearn_native_prep", "hip"): 11,
    ("identical", "_mojolearn_native_kernel", "cuda"): 13, ("identical", "_mojolearn_native_kernel", "hip"): 12,
    ("fast", "_mojolearn_native_kernel", "cuda"): 10, ("fast", "_mojolearn_native_kernel", "hip"): 10,
    ("identical", "_mojolearn_native_series", "cuda"): 13, ("identical", "_mojolearn_native_series", "hip"): 12,
    ("fast", "_mojolearn_native_series", "cuda"): 10, ("fast", "_mojolearn_native_series", "hip"): 10,
    ("identical", "_mojolearn_native_tokenizer", "cuda"): 12, ("identical", "_mojolearn_native_tokenizer", "hip"): 12,
    ("fast", "_mojolearn_native_tokenizer", "cuda"): 9, ("fast", "_mojolearn_native_tokenizer", "hip"): 9,
    ("identical", "_mojolearn_native_decomp", "cuda"): 12, ("identical", "_mojolearn_native_decomp", "hip"): 12,
    ("fast", "_mojolearn_native_decomp", "cuda"): 9, ("fast", "_mojolearn_native_decomp", "hip"): 9,
    ("host", "_mojolearn_native_linear_host", "cuda"): 14, ("host", "_mojolearn_native_linear_host", "hip"): 13,
    ("host", "_mojolearn_native_prep_host", "cuda"): 14, ("host", "_mojolearn_native_prep_host", "hip"): 13,
    ("host", "_mojolearn_native_classical_linear_host", "cuda"): 14, ("host", "_mojolearn_native_classical_linear_host", "hip"): 13,
    ("host", "_mojolearn_native_kernel_host", "cuda"): 11, ("host", "_mojolearn_native_kernel_host", "hip"): 11,
    ("host", "_mojolearn_native_cluster_host", "cuda"): 11, ("host", "_mojolearn_native_cluster_host", "hip"): 11,
    ("host", "_mojolearn_native_byte_lm_host", "cuda"): 10, ("host", "_mojolearn_native_byte_lm_host", "hip"): 11,
    ("host", "_mojolearn_native_manifold_host", "cuda"): 10, ("host", "_mojolearn_native_manifold_host", "hip"): 11,
    ("host", "_mojolearn_native_x_linear_host", "cuda"): 10, ("host", "_mojolearn_native_x_linear_host", "hip"): 11,
    ("host", "_mojolearn_native_x_decomp_host", "cuda"): 10, ("host", "_mojolearn_native_x_decomp_host", "hip"): 11,
    ("host", "_mojolearn_native_x_prep_host", "cuda"): 10, ("host", "_mojolearn_native_x_prep_host", "hip"): 11,
    # lane survival-2 (2026-11-29): the survival family's host group starts at the prep runtime host's row (its sources left
    # that group); no RECORDED_UNIT_PEAK_GIB row, so it gets a runner of its own until a build records its peak.
    ("host", "_mojolearn_native_x_survival_host", "cuda"): 14, ("host", "_mojolearn_native_x_survival_host", "hip"): 13,
    # lane survival-3 (2026-11-29): the survival family's GPU group (one binding) starts at the x_metrics GPU rows; no
    # RECORDED_UNIT_PEAK_GIB row yet.
    ("identical", "_mojolearn_native_survival", "cuda"): 13, ("identical", "_mojolearn_native_survival", "hip"): 13,
    ("fast", "_mojolearn_native_survival", "cuda"): 11, ("fast", "_mojolearn_native_survival", "hip"): 11,
    # lane stats-kit-2 (2026-11-29): the statistics family's host group (its door left the prep runtime host; the kernels stay
    # in x_prep) starts at the survival host's row; no RECORDED_UNIT_PEAK_GIB row until a build records its peak.
    ("host", "_mojolearn_native_x_stats_host", "cuda"): 14, ("host", "_mojolearn_native_x_stats_host", "hip"): 13,
    # lane nf-integrate-1 (2026-12-01): the seventeen new families' groups (lanes nf-*) start at the survival rows (host 14 / 13,
    # identical 13, fast 11); no RECORDED_UNIT_PEAK_GIB row, so each gets a runner of its own until a build records its peak.
    ("identical", "_mojolearn_native_randstreams", "cuda"): 13, ("identical", "_mojolearn_native_randstreams", "hip"): 13,
    ("identical", "_mojolearn_native_statespace", "cuda"): 13, ("identical", "_mojolearn_native_statespace", "hip"): 13,
    ("identical", "_mojolearn_native_seqmc", "cuda"): 13, ("identical", "_mojolearn_native_seqmc", "hip"): 13,
    ("identical", "_mojolearn_native_signal", "cuda"): 13, ("identical", "_mojolearn_native_signal", "hip"): 13,
    ("identical", "_mojolearn_native_astro", "cuda"): 13, ("identical", "_mojolearn_native_astro", "hip"): 13,
    ("identical", "_mojolearn_native_mcrisk", "cuda"): 13, ("identical", "_mojolearn_native_mcrisk", "hip"): 13,
    ("identical", "_mojolearn_native_optimize", "cuda"): 13, ("identical", "_mojolearn_native_optimize", "hip"): 13,
    ("identical", "_mojolearn_native_bayes", "cuda"): 13, ("identical", "_mojolearn_native_bayes", "hip"): 13,
    ("identical", "_mojolearn_native_pharmadev", "cuda"): 13, ("identical", "_mojolearn_native_pharmadev", "hip"): 13,
    ("identical", "_mojolearn_native_chem", "cuda"): 13, ("identical", "_mojolearn_native_chem", "hip"): 13,
    ("identical", "_mojolearn_native_geostat", "cuda"): 13, ("identical", "_mojolearn_native_geostat", "hip"): 13,
    ("identical", "_mojolearn_native_pde", "cuda"): 13, ("identical", "_mojolearn_native_pde", "hip"): 13,
    ("identical", "_mojolearn_native_medimg", "cuda"): 13, ("identical", "_mojolearn_native_medimg", "hip"): 13,
    # lane nf-portfolio-rsf (2026-12-01; registered by untangle-lanes 2026-12-02): portfolio at the optimize rows (it compiles
    # the same ADMM body); the survx random survival forest at the random forest's rows (it compiles the same builder)
    ("identical", "_mojolearn_native_portfolio", "cuda"): 13, ("identical", "_mojolearn_native_portfolio", "hip"): 13,
    ("identical", "_mojolearn_native_survx_rsf", "cuda"): 13, ("identical", "_mojolearn_native_survx_rsf", "hip"): 12,
    ("fast", "_mojolearn_native_randstreams", "cuda"): 11, ("fast", "_mojolearn_native_randstreams", "hip"): 11,
    ("fast", "_mojolearn_native_statespace", "cuda"): 11, ("fast", "_mojolearn_native_statespace", "hip"): 11,
    ("fast", "_mojolearn_native_seqmc", "cuda"): 11, ("fast", "_mojolearn_native_seqmc", "hip"): 11,
    ("fast", "_mojolearn_native_signal", "cuda"): 11, ("fast", "_mojolearn_native_signal", "hip"): 11,
    ("fast", "_mojolearn_native_astro", "cuda"): 11, ("fast", "_mojolearn_native_astro", "hip"): 11,
    ("fast", "_mojolearn_native_mcrisk", "cuda"): 11, ("fast", "_mojolearn_native_mcrisk", "hip"): 11,
    ("fast", "_mojolearn_native_optimize", "cuda"): 11, ("fast", "_mojolearn_native_optimize", "hip"): 11,
    ("fast", "_mojolearn_native_bayes", "cuda"): 11, ("fast", "_mojolearn_native_bayes", "hip"): 11,
    ("fast", "_mojolearn_native_pharmadev", "cuda"): 11, ("fast", "_mojolearn_native_pharmadev", "hip"): 11,
    ("fast", "_mojolearn_native_chem", "cuda"): 11, ("fast", "_mojolearn_native_chem", "hip"): 11,
    ("fast", "_mojolearn_native_geostat", "cuda"): 11, ("fast", "_mojolearn_native_geostat", "hip"): 11,
    ("fast", "_mojolearn_native_pde", "cuda"): 11, ("fast", "_mojolearn_native_pde", "hip"): 11,
    ("fast", "_mojolearn_native_medimg", "cuda"): 11, ("fast", "_mojolearn_native_medimg", "hip"): 11,
    ("fast", "_mojolearn_native_portfolio", "cuda"): 11, ("fast", "_mojolearn_native_portfolio", "hip"): 11,
    ("fast", "_mojolearn_native_survx_rsf", "cuda"): 10, ("fast", "_mojolearn_native_survx_rsf", "hip"): 10,
    ("host", "_mojolearn_native_x_randstreams_host", "cuda"): 14, ("host", "_mojolearn_native_x_randstreams_host", "hip"): 13,
    ("host", "_mojolearn_native_x_statespace_host", "cuda"): 14, ("host", "_mojolearn_native_x_statespace_host", "hip"): 13,
    ("host", "_mojolearn_native_x_seqmc_host", "cuda"): 14, ("host", "_mojolearn_native_x_seqmc_host", "hip"): 13,
    ("host", "_mojolearn_native_x_signal_host", "cuda"): 14, ("host", "_mojolearn_native_x_signal_host", "hip"): 13,
    ("host", "_mojolearn_native_astro_host", "cuda"): 14, ("host", "_mojolearn_native_astro_host", "hip"): 13,
    ("host", "_mojolearn_native_mcrisk_host", "cuda"): 14, ("host", "_mojolearn_native_mcrisk_host", "hip"): 13,
    ("host", "_mojolearn_native_optimize_host", "cuda"): 14, ("host", "_mojolearn_native_optimize_host", "hip"): 13,
    ("host", "_mojolearn_native_x_survx_host", "cuda"): 14, ("host", "_mojolearn_native_x_survx_host", "hip"): 13,
    ("host", "_mojolearn_native_x_mixedmodels_host", "cuda"): 14, ("host", "_mojolearn_native_x_mixedmodels_host", "hip"): 13,
    ("host", "_mojolearn_native_x_causal_host", "cuda"): 14, ("host", "_mojolearn_native_x_causal_host", "hip"): 13,
    ("host", "_mojolearn_native_x_conformal_host", "cuda"): 14, ("host", "_mojolearn_native_x_conformal_host", "hip"): 13,
    ("host", "_mojolearn_native_x_bayes_host", "cuda"): 14, ("host", "_mojolearn_native_x_bayes_host", "hip"): 13,
    ("host", "_mojolearn_native_pharmadev_host", "cuda"): 14, ("host", "_mojolearn_native_pharmadev_host", "hip"): 13,
    ("host", "_mojolearn_native_chem_host", "cuda"): 14, ("host", "_mojolearn_native_chem_host", "hip"): 13,
    ("host", "_mojolearn_native_geostat_host", "cuda"): 14, ("host", "_mojolearn_native_geostat_host", "hip"): 13,
    ("host", "_mojolearn_native_x_pde_host", "cuda"): 14, ("host", "_mojolearn_native_x_pde_host", "hip"): 13,
    ("host", "_mojolearn_native_x_medimg_host", "cuda"): 14, ("host", "_mojolearn_native_x_medimg_host", "hip"): 13,
    ("host", "_mojolearn_native_portfolio_host", "cuda"): 14, ("host", "_mojolearn_native_portfolio_host", "hip"): 13,
    ("host", "_mojolearn_native_survx_rsf_host", "cuda"): 11, ("host", "_mojolearn_native_survx_rsf_host", "hip"): 11,
    # 2026-11-28 (lane lane-loads-2): the families metrics and linalg take their own files; each is a subset of
    # _mojolearn_native_prep / _linear (and their host groups) and starts at that group's row.
    ("identical", "_mojolearn_native_metrics", "cuda"): 13, ("identical", "_mojolearn_native_metrics", "hip"): 13,
    ("fast", "_mojolearn_native_metrics", "cuda"): 11, ("fast", "_mojolearn_native_metrics", "hip"): 11,
    ("identical", "_mojolearn_native_linalg", "cuda"): 13, ("identical", "_mojolearn_native_linalg", "hip"): 13,
    ("fast", "_mojolearn_native_linalg", "cuda"): 11, ("fast", "_mojolearn_native_linalg", "hip"): 11,
    ("host", "_mojolearn_native_metrics_host", "cuda"): 14, ("host", "_mojolearn_native_metrics_host", "hip"): 13,
    ("host", "_mojolearn_native_linalg_host", "cuda"): 14, ("host", "_mojolearn_native_linalg_host", "hip"): 13,
    # _mojolearn_native_x_metrics_host left _mojolearn_native_series_host, which has no row of its own (it plans at
    # the tier's largest row, unit_peak_gib); so does it.
    # lane metrics-split-1 (2026-11-28): the score groups compile a subset of the metrics groups' sources (the R^2
    # and accuracy entries and the R^2 table out of `_mojolearn_metrics` / `_mojolearn_metrics_host`) and start at
    # their rows; no RECORDED_UNIT_PEAK_GIB row, so each gets a runner of its own until a build records its peak.
    ("identical", "_mojolearn_native_score", "cuda"): 13, ("identical", "_mojolearn_native_score", "hip"): 13,
    ("fast", "_mojolearn_native_score", "cuda"): 11, ("fast", "_mojolearn_native_score", "hip"): 11,
    ("host", "_mojolearn_native_score_host", "cuda"): 14, ("host", "_mojolearn_native_score_host", "hip"): 13,
    # lane audit-8 (2026-11-28): `_mojolearn_x_metrics` (release family shared) left _mojolearn_native_metrics for a
    # group of its own, a subset of that group's sources: it starts at that group's row; no RECORDED_UNIT_PEAK_GIB
    # row, so it gets a runner of its own until a build records its peak.
    ("identical", "_mojolearn_native_x_metrics", "cuda"): 13, ("identical", "_mojolearn_native_x_metrics", "hip"): 13,
    # TOMBSTONE (lane nlme-light-1, 2026-11-29): the orchestrator's planning rows 40 (identical) and 24 (host) for the
    # whole nlme groups (build 0.9.1.dev0+9cc6e0bdb3b1: the identical compile stopped by the memory guard at 13.6 GiB,
    # the host compile on one of three legs) are removed with the reason for them: each group is now four units
    # (bindings/merged_groups.json; nlme/unit_abi.mojo), each a subset of the group it left, the GPU groups without the
    # host column. No unit has a recorded peak, so each plans at its tier's largest row (unit_peak_gib) and gets a
    # runner of its own until a build records it (RECORDED_UNIT_PEAK_GIB).
    ("fast", "_mojolearn_native_x_metrics", "cuda"): 11, ("fast", "_mojolearn_native_x_metrics", "hip"): 11,
}
#: THE RECORDED PEAK OF ONE MERGED UNIT ON A FREE RUNNER, GiB (lane fx-build-tools, 2026-11-18): the largest
#: cgroup peak plus swap (GHA/shards/<i>/memory.txt) of a shard job that compiled that one unit, over every leg
#: under ~/mojolearn-evidence/release-candidates/0.8.67.dev0+* (13-52 jobs a unit, sm_89 and sm_80 alike),
#: rounded up to 0.5 (table: ~/mojolearn-evidence/briefs-20261118/fx-build-tools-peaks.txt). It counts the job's
#: page cache and the route's own baseline (a shard of cache hits alone recorded 6.3 GiB), so the sum of two is
#: above what two units compiled side by side hold: the d652a4b0a1 arm assemble jobs compiled host units two at
#: a time at 9.5 GiB. Used only to put units side by side on one runner (pack_units); a packed job's swap is
#: still sized from UNIT_PEAK_GIB, and a unit not named here gets a runner of its own.
RECORDED_UNIT_PEAK_GIB = {
    # lane binding-split-1 (2026-11-28): the trees group's recorded 11.5 is withdrawn. It now also compiles
    # `_mojolearn_iforest` (the isolation forest, out of `_mojolearn_svm` in the kernel group), so it is no longer a
    # subset of what it compiled when recorded; it gets a runner of its own until a build records its peak.
    ("identical", "_mojolearn_native", "cuda"): 12.5,
    # lane binding-split-1: the cluster group's recorded 11.0 is withdrawn for the same reason as the trees group's
    # (it now also compiles `_mojolearn_linkage`, out of `_mojolearn_solver` in the linalg group).
    ("identical", "_mojolearn_native_sequence", "cuda"): 10.0,
    ("host", "_mojolearn_native_classical_family_host", "cuda"): 11.0,
    ("host", "_mojolearn_native_neural_host", "cuda"): 10.5,
    # lane family-host-split-1 (2026-11-28, section 9): the parallel host's recorded 10.5 is withdrawn. It now also
    # compiles the parallel drivers and the four family dispatchers they call statically (what the family host group
    # compiled before the split, recorded 11.0), so it is not packed beside another unit until a build records its peak.
    ("host", "_mojolearn_native_classical_trees_host", "cuda"): 10.0,
    ("host", "_mojolearn_native_tokenizer_host", "cuda"): 10.0,
    ("host", "_mojolearn_native_classical_prep_host", "cuda"): 9.0,
    ("host", "_mojolearn_native_neural_doors_host", "cuda"): 9.0,
    ("host", "_mojolearn_native_orchestration_host", "cuda"): 9.0, ("host", "_mojolearn_native_x_host", "cuda"): 9.0,
    ("host", "_mojolearn_native_xseq_host", "cuda"): 8.5,
    ("host", "_mojolearn_native_byte_trainer_host", "cuda"): 7.5,
    ("host", "_mojolearn_native_classical_decomp_host", "cuda"): 7.5,
    # lane binding-split-1: the forest host group keeps its 6.5 although it gains `_mojolearn_iforest_host` (the
    # isolation forest's oracle host code, out of the kernel host group): a shard of cache hits alone recorded 6.3
    # GiB, and the added closure is a fraction of the kernel host group's, recorded at the same 6.5. DOUBT: a
    # build records the real figure.
    ("host", "_mojolearn_native_forest_host", "cuda"): 6.5, ("host", "_mojolearn_native_host", "cuda"): 6.0,
    ("host", "_mojolearn_native_catalog_host", "cuda"): 6.0, ("host", "_mojolearn_native_classical_host", "cuda"): 6.0,
    ("host", "_mojolearn_native_series_host", "cuda"): 5.5,
    # 2026-11-28 family regroup: a group split off a recorded group is bounded by that group's recorded peak (it
    # compiles a subset of its members), so it packs at the parent's figure until its own job records one.
    ("identical", "_mojolearn_native_linear", "cuda"): 12.5,
    ("identical", "_mojolearn_native_prep", "cuda"): 12.5,
    ("identical", "_mojolearn_native_kernel", "cuda"): 11.5,
    ("identical", "_mojolearn_native_series", "cuda"): 11.5,
    ("identical", "_mojolearn_native_tokenizer", "cuda"): 11.0,
    # lane binding-split-2 (2026-11-28): the decomp group's recorded 11.0 is withdrawn for the same reason as the
    # trees group's (it now also compiles `_mojolearn_decomp`, PCA and TruncatedSVD out of `_mojolearn_estimators`
    # in the linear group); it gets a runner of its own until a build records its peak.
    ("host", "_mojolearn_native_linear_host", "cuda"): 6.0,
    ("host", "_mojolearn_native_prep_host", "cuda"): 6.0,
    ("host", "_mojolearn_native_classical_linear_host", "cuda"): 9.0,
    ("host", "_mojolearn_native_x_metrics_host", "cuda"): 5.5,
    ("host", "_mojolearn_native_kernel_host", "cuda"): 6.5,
    # lane binding-split-1: kept although the group gains `_mojolearn_linkage_host` (the host linkage, out of the
    # linalg host group), as for the forest host group above. DOUBT: a build records the real figure.
    # lane binding-split-2: it also gains `_mojolearn_density_host` (KernelDensity, DBSCAN, the labeled
    # reference, out of the linear host group, recorded at 6.0); kept on the same reasoning, same DOUBT. The device
    # cluster group (no recorded peak since binding-split-1) also gains `_mojolearn_density`.
    # lane binding-split-3: it also gains `_mojolearn_spectral_host` (the spectral host oracle, out of the metrics
    # host group, recorded at 6.0); kept on the same reasoning, same DOUBT. The device cluster group also gains
    # `_mojolearn_spectral`.
    ("host", "_mojolearn_native_cluster_host", "cuda"): 6.5,
    ("host", "_mojolearn_native_byte_lm_host", "cuda"): 9.0,
    ("host", "_mojolearn_native_manifold_host", "cuda"): 9.0,
    ("host", "_mojolearn_native_x_linear_host", "cuda"): 9.0,
    # lane binding-split-2: kept although the group gains `_mojolearn_decomp_host` (the host PCA and TruncatedSVD,
    # out of the linear host group, recorded at 6.0), as for the forest host group above. DOUBT: a build records it.
    # lane binding-split-3: it also gains `_mojolearn_umap_host` (the UMAP host oracle, out of the metrics host
    # group, recorded at 6.0); kept on the same reasoning, same DOUBT. The device decomp group (no recorded peak
    # since binding-split-2) also gains `_mojolearn_umap`.
    ("host", "_mojolearn_native_x_decomp_host", "cuda"): 9.0,
    ("host", "_mojolearn_native_x_prep_host", "cuda"): 9.0,
    # 2026-11-28 (lane lane-loads-2): metrics and linalg, at their parents' figures until their own jobs record one
    ("identical", "_mojolearn_native_metrics", "cuda"): 12.5,
    ("identical", "_mojolearn_native_linalg", "cuda"): 12.5,
    ("host", "_mojolearn_native_metrics_host", "cuda"): 6.0,
    ("host", "_mojolearn_native_linalg_host", "cuda"): 6.0,
}
#: MERGED UNITS SIDE BY SIDE ON ONE RUNNER: a merged compile runs ONE compiler thread (MOJOLEARN_COMPILE_JOBS,
#: default 1: AGENTS.md "Compiles", Andrew 2026-12-06; until then two) and the free runner has 4 vCPU, so up to four
#: units fill its cores, as many as their recorded peaks fit its RAM (pack_units); the workflow's `jobs` input
#: (default auto: the runner's cores) runs them at once (bindings/linux/build_sets.sh pool). One job of fixed cost
#: (free disk, image, checkouts: 5.2 of a 13.4 minute shard, the 15:58Z arm batch of 2026-11-18) then carries
#: several compiles.
UNITS_PER_JOB = 4   # = RUNNER_VCPU below at one compiler thread per unit
#: A per-binding build: two at a time fit a free runner (0.8.24..0.8.52 runs).
PER_BINDING_PEAK_GIB = 6
#: The host producer (tools/release_host_build.py) compiles the host groups one
#: after another (bindings/merged_build.sh host), so its peak is the largest
#: host group's (the single whole-set compile was killed at 16 GB without swap,
#: run 40272710760).
HOST_PRODUCER_PEAK_GIB = max(v for (t, _g, _v), v in UNIT_PEAK_GIB.items() if t == "host")
#: Measured seconds of one merged compile on the 16-vCPU RunPod cpu box (0.8.57,
#: c00c4d800, full46-build.log start/built lines), for `estimate` only.
UNIT_SECONDS_CPU_BOX = {
    ("identical", "cuda"): 1262, ("identical", "hip"): 1295, ("fast", "cuda"): 960, ("fast", "hip"): 960,
    ("host", "cuda"): 2046, ("host", "hip"): 1735, ("adapters", "cuda"): 61, ("adapters", "hip"): 256,
}
#: Per-job fixed cost on a runner: checkout, image pull, pixi env (0.8.52 run
#: jobs.tsv less the route's phases.tsv: ~260 s), and the assemble route over
#: verified hot hits (~240 s).
JOB_OVERHEAD_SECONDS = 260
ASSEMBLE_ROUTE_SECONDS = 240
CPU_BOX_VCPU, RUNNER_VCPU = 16, 4
#: Seconds measured ON a free runner, which replace the scaled cpu-box figure
#: for a whole-set compile; a group's figure is its directory's times its share
#: of the directory's members (unit_seconds). Empty since the 0.8.59 split: the
#: one row it held, the whole merged host compile paging to swap (5275 s, run
#: 40275379578, 78af017e2), measured paging that a group that fits the runner
#: does not do.
UNIT_SECONDS_RUNNER = {}


def units_at_once(text):
    """The workflow's `jobs` input: `auto` (the runner's cores, tools/gha_release_box.sh) or 1..16."""
    text = str(text).strip()
    if text == "auto" or (text.isdigit() and 1 <= int(text) <= 16 and not text.startswith("0")):
        return text
    raise argparse.ArgumentTypeError("--jobs must be auto or 1..16")


def unit_tier(entry):
    """The tier a pool entry compiles: identical, fast, host or adapters."""
    return entry.split(":")[0]


def is_merged(entry):
    """Whether a pool entry is a merged compile: "<tier>:merged_build.sh[:<group>]"."""
    return entry.split(":")[1:2] == ["merged_build.sh"]


def unit_group(entry):
    """The merged group stem a pool entry compiles, or None."""
    parts = entry.split(":")
    return parts[2] if is_merged(entry) and len(parts) > 2 else None


def unit_peak_gib(entry, vendor, merged):
    if not merged:
        return PER_BINDING_PEAK_GIB
    tier = unit_tier(entry)
    row = UNIT_PEAK_GIB.get((tier, unit_group(entry), vendor))
    if row is not None:
        return row
    measured = [v for (t, _g, vv), v in UNIT_PEAK_GIB.items() if t == tier and vv == vendor]
    if measured:
        return max(measured)
    return WHOLE_DIR_PEAK_GIB.get((tier, vendor), max(WHOLE_DIR_PEAK_GIB.values()))


def swap_gib(peak_gib):
    """Swap a job adds for a compile of `peak_gib`: 0 when it fits the runner."""
    need = int(-(-peak_gib * PEAK_HEADROOM // 1))
    return max(0, need - RUNNER_RAM_GIB)


def unit_refusal(entry, vendor, need):
    """The one sentence a plan refuses a compile no free runner can hold with."""
    return (f"the merged compile {entry} for {vendor} needs {need} GiB with headroom (UNIT_PEAK_GIB), more "
            f"than a free runner's {RUNNER_RAM_GIB} GiB plus SWAP_MAX_GIB {SWAP_MAX_GIB} GiB of swap; build it "
            f"on the cpu-box route (`bash tools/release_linux_build.sh <commit> --rent --archs <arch>`)")


def unit_slug(entry):
    """A cache-key-safe name for a pool entry ("identical:merged_build.sh:_mojolearn_native" ->
    "identical-merged_build-_mojolearn_native")."""
    return re.sub(r"[^A-Za-z0-9_.-]", "-", entry.replace(".sh", ""))


def layout_merged(text, environ):
    """Whether a source's bindings/linux/merged_layout.py (its TEXT, None when
    the source predates it) says the merged layout under `environ`: its own
    enabled(), so the default is the source's, never retyped here."""
    if text is None:
        return False
    ns = {"__name__": "source_merged_layout", "__file__": "/source/bindings/linux/merged_layout.py"}
    exec(compile(text, "bindings/linux/merged_layout.py", "exec"), ns)
    try:
        return bool(ns["enabled"](environ))
    except ValueError as exc:
        raise SystemExit(f"merged_layout: {exc}")


def planner_env():
    """The environment the plan evaluates the source with: the box's, which
    the workflow gives no MOJOLEARN_* variable."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("MOJOLEARN_")}
    env["MOJOLEARN_PACKAGE_BYTE_LM"] = "1"
    return env


def source_merged(src):
    """Whether build_sets.sh in SRC builds the merged layout under the planner's env."""
    p = Path(src) / "bindings/linux/merged_layout.py"
    return layout_merged(p.read_text() if p.is_file() else None, planner_env())


def commit_merged(commit, environ=None, root=ROOT):
    """Whether COMMIT's tree builds the merged layout under `environ` (default:
    the planner's), read from its bindings/linux/merged_layout.py by git
    without a checkout; a commit without that file is per-binding."""
    r = subprocess.run(["git", "-C", str(root), "show", f"{commit}:bindings/linux/merged_layout.py"],
                       capture_output=True, text=True)
    return layout_merged(r.stdout if r.returncode == 0 else None, planner_env() if environ is None else environ)


def plan_set(src, modes=None):
    """One set's builds from the SOURCE's own build_sets.sh: its list variables,
    tier_scripts() and pool_jobs() are evaluated (not retyped) with the
    release's MOJOLEARN_PACKAGE_BYTE_LM=1, over its tiers (MODES, the release
    modes the box is given, else build_sets.sh's own default). Returns
    dict(builds=[(entry, is_host)], per_binding=[(entry, is_host)],
    merged=bool, weights={entry: w}, members={entry: n}, shares={entry: f}).
    `builds` is exactly what pool_jobs() runs: the per-binding scripts, or
    (merged) one "<tier>:merged_build.sh:<group>" per group of the source's
    bindings/merged_groups.json, the host groups riding the identical pass; a
    merged build's weight is its members' per-binding weights and its share
    the fraction of its directory's members it compiles."""
    text = (Path(src) / "bindings/linux/build_sets.sh").read_text()
    m = re.search(r"^SCRIPTS=.*?^host_so\(\)", text, re.M | re.S)
    if not m:
        raise SystemExit("plan: bindings/linux/build_sets.sh has no SCRIPTS= ... host_so() block")
    block = text[m.start():m.end() - len("host_so()")]
    tiers = "fast identical"
    t = re.search(r'^TIERS="\$\{MOJOLEARN_BUILD_TIERS:-([a-z ]+)\}"', text, re.M)
    if t:
        tiers = t.group(1)
    if modes:
        tiers = " ".join(modes)
    merged = source_merged(src)
    pj = re.search(r"^pool_jobs\(\) \{.*?^\}\n", text, re.M | re.S)
    if merged and not pj:
        raise SystemExit("plan: the source builds the merged layout but its build_sets.sh has no pool_jobs()")
    script = block + "\nfor t in " + tiers + "; do for s in $(tier_scripts $t); do echo \"P $t:$s\"; done; done\n"
    if pj:
        # pool_jobs() reads MERGED, which the block above set from the source's merged_layout.py
        script += pj.group(0) + "for t in " + tiers + "; do for j in $(pool_jobs $t); do echo \"J $j\"; done; done\n"
    r = subprocess.run(["bash", "-c", "set -u\n" + script], cwd=src, env=planner_env(), capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("plan: evaluating build_sets.sh's lists failed: " + r.stderr.strip()[-400:])
    lines = [line.strip() for line in r.stdout.splitlines() if line.strip()]
    per = [x[2:] for x in lines if x.startswith("P ")]
    jobs = [x[2:] for x in lines if x.startswith("J ")] if pj else per
    for rows in (per, jobs):
        if len(rows) != len(set(rows)):
            raise SystemExit("plan: a build appears twice in one set")
    is_host = lambda e: e.endswith("_host.sh") or e.startswith("host:")
    if merged != any(is_merged(e) for e in jobs):
        raise SystemExit(f"plan: merged_layout.py says {'merged' if merged else 'per-binding'} but pool_jobs() "
                         f"runs {' '.join(jobs)[:200]}")
    pw = lambda e: WEIGHTS.get(e, DEFAULT_HOST_WEIGHT if is_host(e) else DEFAULT_GPU_WEIGHT)
    weights, members, shares = {}, {}, {}
    groups = {}
    for e in jobs:
        if is_merged(e):
            tier, group = unit_tier(e), unit_group(e)
            if group is None:
                raise SystemExit(f"plan: the merged pool job {e} names no group (<tier>:merged_build.sh:<group>)")
            if tier not in groups:
                groups[tier] = source_groups(src, tier)
            names = groups[tier].get(group)
            if not names:
                raise SystemExit(f"plan: the merged {tier} group {group} is not in the source's plan")
            mine = [p for p in per if (is_host(p) if tier == "host" else (not is_host(p) and p.split(":")[0] == tier))]
            if not mine:
                raise SystemExit(f"plan: the merged {tier} build has no member in the per-binding lists")
            scripts = {member_entry(tier, n) for n in names}
            weights[e] = sum(pw(p) for p in mine if p in scripts) or pw(e)
            members[e] = len(names)
            shares[e] = len(names) / sum(len(v) for v in groups[tier].values())
        else:
            weights[e], members[e], shares[e] = pw(e), 1, 1.0
    return dict(builds=[(e, is_host(e)) for e in jobs], per_binding=[(e, is_host(e)) for e in per],
                merged=merged, weights=weights, members=members, shares=shares)


def source_groups(src, tier):
    """{group stem: [members]} the SOURCE's tools/merged_bindings.py plans for
    one directory set on Linux with the byte LM (the planner's environment)."""
    r = subprocess.run([sys.executable, "tools/merged_bindings.py", "plan", "--dir", tier, "--platform", "linux",
                        "--byte-lm", "1"], cwd=src, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"plan: the source's merged plan for {tier} failed: " + r.stderr.strip()[-300:])
    out = {}
    for line in r.stdout.splitlines():
        cells = line.split()
        if len(cells) == 3:
            out[cells[0]] = [n for n in cells[2].split(",") if n]
    return out


def member_entry(tier, name):
    """The per-binding pool entry of a merged member ("identical:build_gbdt.sh",
    "identical:build_core_host.sh" for a host member: the host scripts build
    under the identical numeric mode)."""
    script = "build.sh" if name == "_mojolearn" else "build_" + name[len("_mojolearn_"):] + ".sh"
    return ("identical" if tier == "host" else tier) + ":" + script


def set_builds(src):
    """[(entry, is_host)] of one set, "<tier>:<script>": what build_sets.sh's pool runs (plan_set)."""
    return plan_set(src)["builds"]


def check_counts(src, builds, modes=None):
    """The GPU builds per planned tier must be the verifier's expected bindings."""
    sys.path.insert(0, str(Path(src) / "tools"))
    try:
        from verify_linux_surface_qualification import MODES, expected_bindings
    finally:
        sys.path.pop(0)
    for mode in MODES:
        if modes and mode not in modes:
            continue
        got = sum(1 for e, host in builds if not host and e.split(":")[0] == mode)
        want = len(expected_bindings(mode, True))
        if got != want:
            raise SystemExit(f"plan: {got} {mode} builds, the verifier expects {want}")


def split(builds, shards, weights=None):
    """Longest first onto the least loaded shard (deterministic); `weights`
    (plan_set's) overrides WEIGHTS per entry."""
    weights = weights or {}
    w = lambda e, host: weights.get(e) or WEIGHTS.get(e, DEFAULT_HOST_WEIGHT if host else DEFAULT_GPU_WEIGHT)
    order = sorted(builds, key=lambda b: (-w(*b), b[0]))
    load = [[0, i, []] for i in range(shards)]
    for e, host in order:
        target = min(load, key=lambda x: (x[0], x[1]))
        target[0] += w(e, host)
        target[2].append(e)
    return [dict(shard=i, only=" ".join(sorted(es)), n=len(es), weight=wt) for wt, i, es in sorted(load, key=lambda x: x[1])]


#: Upload-slot jobs per set the Mac mints at least (a merged set plans one
#: shard per compile: the identical, fast and host groups, the adapters, plus
#: the assemble job; 4 + 4 + 5 + 1 + 1 at the 0.8.59 split, with room to add
#: a group). The plan refuses a source that needs more (build_plan).
#: 24 after the 2026-11-07 host split (docs/build/HOT_GROUPS.md section 6):
#: a Linux set planned 4 identical + 17 host compiles + the assemble job = 22.
#: 56 since the 2026-11-28 family regroup (section 7; one release family per merged file): a Linux set plans
#: 10 identical + 10 fast + 29 host compiles + the adapters + the assemble job = 51, and five to spare; each
#: job is 80 presigned PUTs (SLOTS_PER_JOB), nothing else. Units share runners where their recorded peaks fit
#: (pack_units), so the runner jobs are fewer than the compiles.
#: 64 since the metrics and linalg families took their own files (2026-11-28, lane lane-loads-2): 12 identical +
#: 12 fast + 31 host compiles + the adapters + the assemble job = 57, and seven to spare.
#: Lane host-split-1 (2026-11-28, section 8) adds one host compile (the composition host): 58, and six to spare.
#: Lane family-host-split-1 (2026-11-28, section 9) adds three (the cluster, metrics and linalg runtime hosts): 61,
#: and three to spare.
#: Lane survival-2 (2026-11-29) adds one host compile (the survival host): 62, and two to spare.
#: Lane survival-3 (2026-11-29) adds the survival GPU group (one identical and one fast compile): 64, and two to spare.
#: Lane stats-kit-2 (2026-11-29, merged by merge-wave-7) adds one host compile (the statistics host): 65, and one to spare.
#: Lane audit-build (2026-11-29) recounted bindings/merged_groups.json after wave 6, whose family lanes added groups the
#: running sum above never counted (fft, image, pkpd, x_pmx in both tiers, nlme identical, and their host groups):
#: a Linux set under MOJOLEARN_RELEASE_MODES "fast identical" plans 20 identical + 19 fast + 42 host compiles + the
#: adapters + the assemble job = 83 (identical alone: 64), so 66 refused the plan. 86: three to spare.
#: Lane nlme-light-1 (2026-11-29) adds three identical and three host compiles (the nlme units): 89; 92, three to spare.
#: Lane laplace-defer-1 (2026-11-30) removes the two jet-Laplace units' groups (two identical, two host compiles; the units
#: were deleted 2026-12-01, docs/TOMBSTONES.md MOJOLEARN_NLME_JETS; Laplace runs in the ordinary nlme units): 85; 88, three to spare.
#: Lane nf-integrate-1 (2026-12-01) adds the seventeen new families: 13 identical, 13 fast and 17 host compiles
#: (bindings/merged_groups.json now 34 identical + 32 fast + 60 host + the adapters + the assemble job = 128); 131,
#: three to spare.
#: post090-next (2026-12-03, measurement build of 2fe1260545): the post-0.9.0 waves (x_conformal's merged group, the
#: new-family and fast-pass groups) brought a "fast identical" set to 141 merged compiles + the assemble job = 142, and
#: 131 refused the plan before any compile. 145: three to spare (one set's matrix stays under GITHUB_MATRIX_MAX).
MERGED_JOBS_PER_SET = 145
#: GitHub Actions' limit on the jobs one matrix generates per workflow run (build_plan refuses a plan above it).
GITHUB_MATRIX_MAX = 256


def unit_seconds(entry, vendor, merged, share=1.0):
    """Estimated compile seconds of one shard entry on a free runner: the cpu
    box's measured seconds of the whole directory set, times the group's
    `share` of its members, scaled by the compiler workers the runner's 4 vCPU
    cannot run at once (AMD GPU tiers: 8 workers; everything else 2, which a
    runner runs at full width). No swap penalty is modelled: a lower bound."""
    if not merged:
        return WEIGHTS.get(entry, DEFAULT_GPU_WEIGHT)
    tier = unit_tier(entry)
    if (tier, vendor) in UNIT_SECONDS_RUNNER:
        return int(UNIT_SECONDS_RUNNER[(tier, vendor)] * share)
    base = UNIT_SECONDS_CPU_BOX.get((tier, vendor), max(UNIT_SECONDS_CPU_BOX.values()))
    workers = 8 if vendor == "hip" and tier in ("identical", "fast") else 2
    return int(base * share * min(workers, CPU_BOX_VCPU) / min(workers, RUNNER_VCPU))


def estimate(include, merged, sets, host, host_donor=False, shares=None, compile_only=False):
    """{arch: dict(jobs, wall_s, runner_s)} and the run's totals, from the plan's rows."""
    out, adapters = {}, lambda v: UNIT_SECONDS_CPU_BOX[("adapters", v)]
    shares = shares or {}
    for arch in sets:
        vendor = ARCHS[arch]
        rows = [r for r in include if r["arch"] == arch]
        # merged units of one row run side by side (pack_units): the row takes its longest unit's seconds. A shard
        # builds no adapters (tools/gha_release_box.sh, 2026-11-26): only the assemble job does
        shard_s = [JOB_OVERHEAD_SECONDS + (max(unit_seconds(e, vendor, merged, shares.get(e, 1.0))
                                               for e in r["only"].split()) if merged else
                                           sum(unit_seconds(e, vendor, merged, shares.get(e, 1.0))
                                               for e in r["only"].split()) // 2) for r in rows]
        asm = 0 if compile_only else JOB_OVERHEAD_SECONDS + ASSEMBLE_ROUTE_SECONDS + (adapters(vendor) if arch != "sm_80" else 0)
        out[arch] = dict(jobs=len(rows) + (0 if compile_only else 1), wall_s=max(shard_s or [0]) + asm, runner_s=sum(shard_s) + asm,
                         swap_gib=max([r["swap_gib"] for r in rows] or [0]))
    if host:
        # the producer compiles the host groups one after another: the whole set's seconds
        h = JOB_OVERHEAD_SECONDS + unit_seconds("host:merged_build.sh", "cuda", True) + ASSEMBLE_ROUTE_SECONDS
        # the donor is an uploaded build, else this run's first device set (its assemble job)
        donor_wall = out[sets[0]]["wall_s"] if sets and not host_donor else 0
        out["host"] = dict(jobs=1, wall_s=donor_wall + h, runner_s=h, swap_gib=swap_gib(HOST_PRODUCER_PEAK_GIB))
    total = dict(jobs=1 + sum(v["jobs"] for v in out.values()), wall_s=max([v["wall_s"] for v in out.values()] or [0]),
                 runner_s=sum(v["runner_s"] for v in out.values()))
    return out, total


def recorded_peak_gib(entry, vendor):
    """RECORDED_UNIT_PEAK_GIB of one merged entry, or None (never packed)."""
    return RECORDED_UNIT_PEAK_GIB.get((unit_tier(entry), unit_group(entry), vendor))


def pack_units(rows, per_job=UNITS_PER_JOB, ram_gib=RUNNER_RAM_GIB):
    """SEVERAL MERGED UNITS PER SHARD JOB (lane fx-build-tools, 2026-11-18). ROWS are one set's one-unit shard
    rows (build_plan); units whose RECORDED peaks sum to the runner's RAM or less share a job, up to PER_JOB at
    once (they run side by side, so the job's wall is about its longest unit's, not the sum). Largest first, each
    takes the largest partners that still fit; deterministic. A unit without a recorded peak, or with no partner
    that fits, keeps a job of its own. A packed row keeps its first unit's shard index (each index names that
    job's upload slots, tools/bincache.py plan_lines, so it stays unique and inside jobs_per_set); its planning
    peak is the sum of its units' UNIT_PEAK_GIB, and its swap is sized from that."""
    if per_job < 2:
        return rows
    order = sorted(rows, key=lambda r: (-(recorded_peak_gib(r["only"], r["vendor"]) or ram_gib + 1), r["only"]))
    used, out = set(), []
    for r in order:
        if r["only"] in used:
            continue
        used.add(r["only"])
        group = [r]
        load = recorded_peak_gib(r["only"], r["vendor"])
        if load is not None:
            for c in order:
                if len(group) >= per_job:
                    break
                peak = recorded_peak_gib(c["only"], c["vendor"])
                if c["only"] in used or peak is None or load + peak > ram_gib:
                    continue
                used.add(c["only"])
                group.append(c)
                load += peak
        if len(group) == 1:
            out.append(r)
            continue
        entries = sorted(e for g in group for e in g["only"].split())
        peak = sum(g["peak_gib"] for g in group)
        out.append(dict(r, shard=min(g["shard"] for g in group), only=" ".join(entries), n=len(entries),
                        weight=sum(g["weight"] for g in group), peak_gib=peak, swap_gib=swap_gib(peak),
                        unit=unit_slug(" ".join(entries))))
    return sorted(out, key=lambda r: (r["set_index"], r["shard"]))


def build_plan(src, tokens, shards, modes=None, host_donor=False, compile_groups="", skip_units=""):
    """The run's plan document: one shard row per compile slice (merged: one
    compile per row), its swap, the device sets, the host producer, and the
    estimate. Refuses what a free runner cannot build."""
    if not tokens or len(set(tokens)) != len(tokens) or any(t not in ARCHS and t != "host" for t in tokens):
        raise SystemExit(f"plan: sets must be distinct names from {' '.join(ARCHS)} host")
    if not 1 <= shards <= 16:
        raise SystemExit("plan: shards must be 1..16")
    host = "host" in tokens
    sets = [t for t in tokens if t != "host"]
    if host and not sets and not host_donor:
        raise SystemExit("plan: the host producer needs a donor runtime build: a device set in the same run "
                         "or host_donor_url (tools/release_github_build.py run --host --host-donor DIR)")
    include, merged, nbuilds, members, shares = [], None, 0, {}, {}
    jobs_per_set = shards + 1
    if sets:
        ps = plan_set(src, modes)
        builds, merged, members, shares = ps["builds"], ps["merged"], ps["members"], ps["shares"]
        nbuilds = len(builds)
        # the verifier's bindings are the per-binding members, in either layout
        check_counts(src, ps["per_binding"], modes)
        if merged:
            # ONE merged compile per shard: a merged file is one `mojo build` and cannot be split
            shards = len(builds)
            if shards + 1 > MERGED_JOBS_PER_SET:
                raise SystemExit(f"plan: {shards} merged compiles per set need {shards + 1} upload-slot jobs, more "
                                 f"than the {MERGED_JOBS_PER_SET} the Mac mints (MERGED_JOBS_PER_SET)")
            jobs_per_set = MERGED_JOBS_PER_SET
        for si, arch in enumerate(sets):
            vendor = ARCHS[arch]
            for sh in split(builds, shards, ps["weights"]):
                if not sh["n"]:
                    continue
                entries = sh["only"].split()
                peak = max(unit_peak_gib(e, vendor, merged) for e in entries)
                sw = swap_gib(peak)
                if sw > SWAP_MAX_GIB:
                    raise SystemExit("plan: " + unit_refusal(sh["only"], vendor, sw + RUNNER_RAM_GIB))
                include.append(dict(arch=arch, vendor=vendor, set_index=si, swap_gib=sw, peak_gib=peak,
                                    unit=unit_slug(sh["only"]) if merged else f"shard{sh['shard']}", **sh))
    if compile_groups:
        if not merged or host:
            raise SystemExit("compile-groups requires a merged device set and no host producer")
        known = {r["only"] for r in include}
        selected = ({e for e in known if unit_tier(e) not in ("host", "adapters")}
                    if compile_groups == "device" else set(compile_groups.split()))
        if not selected or selected - known:
            raise SystemExit("compile-groups contains unknown or empty selections: " + " ".join(sorted(selected - known)))
        include = [r for r in include if r["only"] in selected]
        nbuilds = len(selected)
    skipped = []
    # the assemble job's swap covers every unit of the set: a skipped unit the cache misses compiles there
    assemble_swap = max([r["swap_gib"] for r in include] or [0])
    if skip_units:
        # A B ARM'S BASE UNITS (lane arm-build-reuse, 2026-11-16; tools/release_reuse.py unit_plan): a merged
        # compile whose source closure names none of the arm's defines has the base build's content key
        # (tools/bincache.py scope_build_defines), so its archive is in the binding cache and its shard job would
        # only fetch it. It gets no shard job; the assemble job's unchanged route takes it from the cache (a miss
        # compiles there: slower, never wrong). An entry this plan does not know is refused, never guessed.
        if not merged or compile_groups:
            raise SystemExit("skip-units requires a merged device set and no compile-groups")
        skip = set(skip_units.split())
        known = {r["only"] for r in include}
        if skip - known:
            raise SystemExit("skip-units names entries this plan does not build: " + " ".join(sorted(skip - known)))
        skipped = sorted({r["only"] for r in include if r["only"] in skip})
        include = [r for r in include if r["only"] not in skip]
    if merged and not compile_groups:
        # units side by side on one runner, after the skips (a skip names one unit): pack_units
        include = [r for si in range(len(sets)) for r in pack_units([r for r in include if r["set_index"] == si])]
    per_set, total = estimate(include, bool(merged), sets, host, host_donor, shares, bool(compile_groups))
    return dict(matrix=dict(include=include), sets=sets, host=host, builds=nbuilds, shards=shards,
                jobs_per_set=jobs_per_set, modes=list(modes or []),
                layout=None if merged is None else ("merged" if merged else "per-binding"), members=members,
                compile_groups=compile_groups, compile_only=bool(compile_groups), skipped_units=skipped,
                assemble_swap_gib=assemble_swap,
                host_swap_gib=swap_gib(HOST_PRODUCER_PEAK_GIB) if host else 0,
                # Who offers the vendor-neutral host groups to the binding cache
                # (HOST_GROUPS_OWNER): the owner leg; every other set reads them
                # from the cache or compiles a copy for its own tree only.
                host_groups=dict(owner=HOST_GROUPS_OWNER, roles={s: host_groups_role(s) for s in sets}),
                estimate=dict(per_set=per_set, total=total))


def cmd_plan(a):
    import release_modes
    modes = release_modes.parse_modes(a.modes) if a.modes else None
    doc = build_plan(a.src, a.sets.split(), a.shards, modes, a.host_donor, a.compile_groups, a.skip_units)
    rows = len(doc["matrix"]["include"])
    if a.github_output and rows > GITHUB_MATRIX_MAX:
        # lane untangle-1 (2026-11-29; audit-build OPEN 7): GitHub refuses a matrix of more rows than
        # GITHUB_MATRIX_MAX, and only once the run starts. The rows are already packed (pack_units: units with
        # recorded peaks that fit one runner share it); `run` dispatches one set per workflow run (--arch), so a
        # dispatch naming several sets (gfx950 beside three others) is split into one run per set.
        raise SystemExit(f"plan: {rows} shard rows over {len(doc['sets'])} sets exceed GitHub's {GITHUB_MATRIX_MAX}-job "
                         "matrix after packing (pack_units); dispatch the sets in separate runs (run --arch <set>)")
    text = json.dumps(doc, indent=1)
    if a.json:
        Path(a.json).write_text(text + "\n")
    if a.github_output:
        with open(a.github_output, "a") as fh:
            fh.write("matrix=" + json.dumps(doc["matrix"], separators=(",", ":")) + "\n")
            fh.write("sets=" + json.dumps(doc["sets"], separators=(",", ":")) + "\n")
            # a set whose every unit is skipped still assembles (from the cache): the shard job then has no matrix
            fh.write("has_devices=" + ("true" if doc["sets"] else "false") + "\n")
            fh.write("has_shards=" + ("true" if doc["matrix"]["include"] else "false") + "\n")
            fh.write("host=" + ("true" if doc["host"] else "false") + "\n")
            fh.write("host_donor=" + ("true" if doc["host"] and a.host_donor else "false") + "\n")
            fh.write("jobs_per_set=%d\n" % doc["jobs_per_set"])
            fh.write("assemble_swap_gib=%d\n" % doc["assemble_swap_gib"])
            fh.write("host_swap_gib=%d\n" % doc["host_swap_gib"])
    print(f"layout {doc['layout']}, modes {' '.join(doc['modes']) or 'build_sets.sh default'}, "
          f"{doc['builds']} compiles per set")
    for entry in doc["skipped_units"]:
        print(f"skipped (the base build's archive, taken by the assemble job from the binding cache): {entry}")
    for row in doc["matrix"]["include"]:
        print(f"{row['vendor']}-{row['arch']} shard {row['shard']} [{row['unit']}]: {row['n']} builds, "
              f"weight {row['weight']}, planning peak {row['peak_gib']} GiB, swap {row['swap_gib']} GiB")
    for s, role in doc["host_groups"]["roles"].items():
        print(f"host groups {s}: " + ("owner (its archives go to the binding cache)" if role == "owner" else
                                      f"fetch from the cache, else compile for this tree only "
                                      f"(owner {doc['host_groups']['owner']})"))
    if doc["host"]:
        print("host producer: tools/release_host_build.py build, donor "
              + ("host_donor_url" if a.host_donor else f"this run's {doc['sets'][0]} set"))
    est = doc["estimate"]
    for k, v in est["per_set"].items():
        print(f"estimate {k}: {v['jobs']} jobs, wall >= {v['wall_s'] // 60} min, "
              f"{v['runner_s'] // 60} runner-min, swap {v['swap_gib']} GiB")
    t = est["total"]
    print(f"estimate run: {t['jobs']} jobs (free runners run 20 at once), wall >= {t['wall_s'] // 60} min, "
          f"{t['runner_s'] // 60} runner-min (cpu-box seconds scaled to 4 vCPU; swap paging not modelled)")
    return 0


def cmd_estimate(a):
    """The plan of a source (default this checkout) without a runner: jobs, swap and wall time."""
    import release_modes
    modes = release_modes.parse_modes(a.modes) if a.modes else None
    doc = build_plan(a.src, a.sets.split(), a.shards, modes, True)
    print(json.dumps(dict(layout=doc["layout"], modes=doc["modes"], jobs_per_set=doc["jobs_per_set"],
                          shards=[dict((k, r[k]) for k in ("arch", "unit", "only", "peak_gib", "swap_gib"))
                                  for r in doc["matrix"]["include"]],
                          estimate=doc["estimate"]), indent=1))
    return 0


def cmd_layout(a):
    """The binding layout a commit builds: `merged` or `per-binding`. Default:
    under this process's MOJOLEARN_MERGED_BINDINGS (the cpu-box route passes
    it on to the box when set); --planner: under the GitHub box's environment."""
    env = None if a.planner else {k: v for k, v in os.environ.items() if k == "MOJOLEARN_MERGED_BINDINGS"}
    print("merged" if commit_merged(a.commit, env) else "per-binding")
    return 0


def cmd_job_map(a):
    """This job's URL map: the Mac's (read from the event, masked, fetched)
    with only this job's PUT slots, or a header-only map (no R2: every build
    compiles, none uploads) when the dispatch passed none."""
    event = json.loads(Path(a.event).read_text()) if a.event else {}
    url = ((event.get("inputs") or {}).get("map_url") or "").strip()
    dest = Path(a.dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    first = (a.set_index * a.jobs_per_set + a.job) * SLOTS_PER_JOB
    mine = {"%03d" % i for i in range(first, first + SLOTS_PER_JOB)} if a.job >= 0 else set()
    if url:
        print("::add-mask::" + url, flush=True)
        with urllib.request.urlopen(url, timeout=120) as r:
            text = r.read().decode()
        keep, puts, gets = [], 0, 0
        for line in text.splitlines():
            parts = line.split("\t")
            if parts[0] == "put":
                if len(parts) == 3 and parts[1] in mine:
                    keep.append(line)
                    puts += 1
                continue
            gets += parts[0] == "get"
            keep.append(line)
        body = "\n".join(keep) + "\n"
    else:
        body = "#partition\t%s\n#image\t%s\n#leg\tgha-%s\n" % (partition(), IMAGE_DECL, a.leg or "local")
        gets = puts = 0
    fd = os.open(str(dest), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(body)
    print(f"map: {'R2' if url else 'none (no R2: the hot directory and actions/cache only, nothing uploads)'}, "
          f"{gets} gets, {puts} upload slots for this job")
    if a.github_output:
        # whether R2 is the cache: without it the job reads and writes actions/cache
        with open(a.github_output, "a") as fh:
            fh.write("r2=%s\n" % ("true" if url else "false"))
    return 0


def cmd_donor(a):
    """The host job's donor build from the event's presigned host_donor_url:
    fetched (the URL masked, never printed), its sha256 checked against the
    event's host_donor_sha256, extracted under DEST (DEST/build)."""
    import tarfile
    inputs = (json.loads(Path(a.event).read_text()).get("inputs") or {}) if a.event else {}
    url = (inputs.get("host_donor_url") or "").strip()
    want = (inputs.get("host_donor_sha256") or "").strip()
    if not url:
        raise SystemExit("donor: the dispatch carries no host_donor_url")
    if not re.fullmatch(r"[0-9a-f]{64}", want):
        raise SystemExit("donor: host_donor_sha256 must be 64 hex")
    print("::add-mask::" + url, flush=True)
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    arc = dest / "donor.tar.gz"
    with urllib.request.urlopen(url, timeout=600) as r, open(arc, "wb") as fh:
        shutil.copyfileobj(r, fh, 1 << 20)
    got = sha256(arc)
    if got != want:
        raise SystemExit(f"donor: the fetched archive is {got}, the dispatch named {want}")
    with tarfile.open(arc) as tf:
        names = tf.getnames()
        if not names or any(n not in ("build", "GHA") and not n.startswith(("build/", "GHA/")) for n in names):
            raise SystemExit("donor: the archive holds more than build/ and its GHA evidence")
        tf.extractall(dest, filter="data")
    arc.unlink()
    proof = json.loads((dest / "build" / "build-provenance.json").read_text())
    rev = proof.get("source_commit", "")
    if not re.fullmatch(r"[0-9a-f]{40}", rev):
        raise SystemExit("donor: the donor proof names no source commit")
    print(f"donor: build of {rev[:12]}, sha256 {got[:16]}.. verified")
    if a.github_output:
        with open(a.github_output, "a") as fh:
            fh.write("revision=%s\n" % rev)
    return 0


# ---------------------------------------------------------------- the Mac
def read_creds(path=None):
    path = Path(os.path.expanduser(path or os.environ.get("MOJOLEARN_R2_CREDS", "~/.mojolearn_r2")))
    creds = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[7:]
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            creds[k.strip()] = v.strip().strip("'\"")
    need = ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET")
    if not all(creds.get(k) for k in need):
        raise SystemExit(f"{path} lacks one of {', '.join(need)}")
    return {k: creds[k] for k in need}


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()


def gh(*args, check=True):
    r = subprocess.run([GH, *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args[:3])} exited {r.returncode}: {r.stderr.strip()[-300:]}")
    return r.stdout


#: `gh` failures that say nothing about the run: GitHub's quota and abuse refusals (HTTP 403/429, "secondary rate
#: limit", the "scraping" notice), its 5xx answers and the network. On 2026-11-13 ten candidate controllers (30 legs
#: polling every minute) emptied the 5000/h core quota and the "scraping" refusal of `gh run view` killed legs whose
#: runs went on to succeed. These are retried, never a failed leg.
RETRYABLE_GH = re.compile(r"http (403|429|5\d\d)\b|rate limit|scraping|abuse detection|error connecting|"
                          r"connection reset|connection refused|timed out|timeout|unexpected eof|"
                          r"temporarily unavailable|tls handshake", re.I)
#: the quota part of RETRYABLE_GH: wait for the quota's reset, not a fixed pause
RATE_LIMITED_GH = re.compile(r"http (403|429)\b|rate limit|scraping|abuse detection", re.I)
#: a run polled this long is polled at LONG_POLL_SECONDS (a 30-leg wave fits the quota)
LONG_RUN_SECONDS = 600
LONG_POLL_SECONDS = 300


def gh_retryable(text):
    return bool(RETRYABLE_GH.search(str(text)))


def rate_limit_wait():
    """Seconds to wait after a quota refusal: until `gh api rate_limit` says the core quota resets when it is
    empty (that endpoint costs no quota), else one minute (a secondary limit); 60 to 3600 s, 300 s when unreadable."""
    r = subprocess.run([GH, "api", "rate_limit", "--jq", '.resources.core | "\\(.remaining) \\(.reset)"'],
                       capture_output=True, text=True)
    try:
        remaining, reset = (int(x) for x in r.stdout.split())
    except ValueError:
        return 300
    if remaining > 0:
        return 60
    return int(min(3600, max(60, reset - time.time() + 5)))


def gh_read(*args, deadline=None):
    """A READ-ONLY `gh` call (run view, run list, workflow list, run download) retried while it fails for a
    retryable reason (RETRYABLE_GH): quota refusals sleep until the quota resets, the rest back off from 30 s
    to 10 min. Never used for a workflow dispatch (a dispatch is not repeated). Raises the last error when the
    failure is not retryable or the next wait would pass DEADLINE (time.time() seconds)."""
    pause = 30
    while True:
        try:
            return gh(*args)
        except RuntimeError as exc:
            if not gh_retryable(exc):
                raise
            wait = rate_limit_wait() if RATE_LIMITED_GH.search(str(exc)) else pause
            pause = min(pause * 2, 600)
            if deadline is not None and time.time() + wait >= deadline:
                raise
            say(f"gh {' '.join(args[:2])}: retryable failure, again in {wait} s: {str(exc)[-160:]}")
            time.sleep(wait)


def poll_pause(base, running_seconds):
    """The pause between two status reads of a run: BASE while the run is young, LONG_POLL_SECONDS once it has
    run LONG_RUN_SECONDS (a shard compile takes tens of minutes; a minute's poll only spends quota)."""
    if running_seconds is None or running_seconds < LONG_RUN_SECONDS:
        return base
    return max(base, LONG_POLL_SECONDS)


def workflow_id():
    """The workflow's numeric id. A workflow that is not on the default branch
    yet is found by its path among the registered ones (GitHub resolves a
    file name only on the default branch)."""
    out = gh_read("api", "--paginate", "repos/{owner}/{repo}/actions/workflows",
                  "--jq", '.workflows[] | "\\(.id) \\(.path)"')
    for line in out.splitlines():
        wid, _, path = line.strip().partition(" ")
        if path == ".github/workflows/" + WORKFLOW and wid.isdigit():
            return wid
    raise SystemExit(f".github/workflows/{WORKFLOW} is not registered with GitHub (docs/RELEASE_CHECKLIST.md 2d)")


def tooling_ref(ref, recorded=""):
    """(branch, sha): the branch the workflow runs from must hold exactly this
    checkout's HEAD, and the route files must be committed.

    RECORDED is the tooling sha a measurement build recorded at its first launch (release_candidate.py). On a
    resume the branch may have moved on (2026-11-13: origin/main moved under the tooling checkout and every resume
    refused with "push it"). The run then uses the branch tip, which is accepted when the tip still holds RECORDED
    and its route files (the bytes the runners use) are the recorded ones and this checkout's; the returned sha is
    the tip, the commit the run reports."""
    head = git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain", "--", *ROUTE_FILES)
    if dirty:
        raise SystemExit("the GitHub route's files are not committed here:\n" + dirty)
    branch = ref or git("rev-parse", "--abbrev-ref", "HEAD")
    remote = subprocess.run(["git", "-C", str(ROOT), "ls-remote", "origin", "refs/heads/" + branch],
                            capture_output=True, text=True).stdout.split()
    if remote and remote[0] == head:
        return branch, head
    if remote and recorded:
        tip = remote[0]
        why = recorded_tooling_problem(branch, tip, head, recorded)
        if why is None:
            say(f"origin/{branch} moved to {tip[:12]}; it holds the recorded tooling {recorded[:12]} with the same "
                f"route files, so the run uses it")
            return branch, tip
        raise SystemExit(f"origin/{branch} is {tip[:12]}, the recorded tooling {recorded[:12]}: {why}")
    raise SystemExit(f"origin/{branch} is {remote[0][:12] if remote else 'absent'}, this checkout is "
                     f"{head[:12]}: push it (the runners use the pushed tooling)")


def recorded_tooling_problem(branch, tip, head, recorded):
    """Why the branch TIP cannot stand in for the RECORDED tooling sha, or None (see tooling_ref)."""
    def ok(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True).returncode == 0
    if not ok("cat-file", "-e", tip + "^{commit}"):
        ok("fetch", "-q", "--no-write-fetch-head", "origin", "refs/heads/" + branch)
        if not ok("cat-file", "-e", tip + "^{commit}"):
            ok("fetch", "-q", "--no-write-fetch-head", "origin", tip)
    if not ok("merge-base", "--is-ancestor", recorded, tip):
        return "the branch no longer holds the recorded sha (push a branch that does, or pass --ref)"
    if not ok("diff", "--quiet", recorded, tip, "--", *ROUTE_FILES):
        return "the route files changed since the recorded sha (" + ", ".join(ROUTE_FILES[-2:]) + " ...)"
    if not ok("diff", "--quiet", head, tip, "--", *ROUTE_FILES):
        return f"this checkout ({head[:12]}) has other route files than the branch tip; push it"
    return None


def mint_map(creds, jobs_per_set, nsets, leg, want_keys=(), listing=None):
    """The run's URL map, stored in R2; (presigned GET of it, its key, GETs in it). WANT_KEYS (the predicted keys of
    the groups with no shard job, group_reuse.skip_plan) are in the map however old their objects are."""
    import bincache
    lines, n_get, _ = bincache.plan_lines(creds, partition(), IMAGE_DECL, leg, jobs_per_set * nsets * SLOTS_PER_JOB,
                                          expires=MAP_HOURS * 3600, want_keys=want_keys, listing=listing)
    key = f"{MAP_PREFIX}/{leg}.tsv"
    status, _ = bincache.r2_request(creds, "PUT", key, data=("\n".join(lines) + "\n").encode())
    if status != 200:
        raise SystemExit(f"could not store the URL map in R2 (HTTP {status})")
    return bincache.presign("GET", key, MAP_HOURS * 3600, creds), key, n_get


def find_run(tag, branch, wid, tries=30, pause=5):
    for _ in range(tries):
        rows = json.loads(gh_read("run", "list", "--workflow", wid, "--branch", branch, "--event", "workflow_dispatch",
                             "--limit", "30", "--json", "databaseId,displayTitle,headSha,url") or "[]")
        for r in rows:
            if tag in (r.get("displayTitle") or ""):
                return r
        time.sleep(pause)
    raise SystemExit(f"no {WORKFLOW} run titled with {tag} appeared")


def seconds(a, b):
    try:
        f = lambda s: dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
        return int((f(b) - f(a)).total_seconds())
    except (TypeError, ValueError, AttributeError):
        return None


def wait_run(run_id, timeout_min, pause):
    """The run's final view. Its status is read every PAUSE seconds while the run is young and every
    LONG_POLL_SECONDS after LONG_RUN_SECONDS (poll_pause); a status read that fails for a retryable reason
    (gh_read: the network, 5xx, quota or "scraping" refusals) is retried, never a failed leg. Both 216d04c7c
    collectors exited on a transient api.github.com error while their remote jobs continued (2026-10-26); thirty
    legs at one poll a minute emptied the core quota and the refusals killed legs whose runs succeeded
    (2026-11-13)."""
    deadline = time.time() + timeout_min * 60
    began = time.time()
    last = None
    while True:
        view = json.loads(gh_read("run", "view", str(run_id), "--json",
                                  "status,conclusion,jobs,headSha,url,createdAt,updatedAt", deadline=deadline))
        jobs = view.get("jobs") or []
        line = ", ".join(f"{j['name']}={j.get('conclusion') or j.get('status')}" for j in jobs)
        if line != last:
            say(f"run {run_id} {view.get('status')}: {line}")
            last = line
        if view.get("status") == "completed":
            return view
        if time.time() > deadline:
            raise SystemExit(f"run {run_id} did not finish in {timeout_min} min ({view.get('url')})")
        running = seconds(view.get("createdAt"), dt.datetime.now(dt.timezone.utc).isoformat())
        time.sleep(poll_pause(pause, max(running or 0, time.time() - began)))


def verify_tree(release_build, vendor, arch, commit):
    """release.py's verify_leg_tree, read-only: a complete proof of COMMIT and
    every binary it names on disk with its sha256."""
    rb = Path(release_build)
    try:
        proof = json.loads((rb / "build" / "build-provenance.json").read_text())
    except (OSError, ValueError):
        return False, f"no build proof under {rb}"
    if proof.get("complete") is not True or proof.get("build_exit") != 0 or proof.get("source_commit") != commit:
        return False, "the build proof is not complete, not exit 0 or not of " + commit[:12]
    ext = dict(proof.get("extensions") or {}, **(proof.get("host_extension") or {}))
    if not ext:
        return False, "the proof names no binary"
    for name, digest in ext.items():
        parts = Path(name).parts
        if parts[:3] != ("mojolearn", vendor, arch):
            return False, f"the proof names {name}, outside {vendor}/{arch}"
        p = rb / "build" / "sets" / Path(*parts[1:])
        if not p.is_file() or sha256(p) != digest:
            return False, f"{name} is missing or not the proof's bytes"
    # The runtime closure (.libs/) is not in the proof; the set's manifest
    # names every staged library and its sha256 (an artifact upload that
    # drops dot-directories loses it silently).
    set_dir = rb / "build" / "sets" / vendor / arch
    try:
        staged = json.loads((set_dir / "manifest.json").read_text()).get("staged_libs") or []
    except (OSError, ValueError):
        return False, "no manifest.json in the set"
    if not staged:
        return False, "the manifest names no staged runtime library"
    for lib in staged:
        p = set_dir / ".libs" / lib["name"]
        if not p.is_file() or sha256(p) != lib["sha256"]:
            return False, f".libs/{lib['name']} is missing or not the manifest's bytes"
    return True, (f"{len(proof['extensions'])} set binaries + {len(proof.get('host_extension') or {})} host"
                  f" + {len(staged)} runtime libraries, all as proved")


def host_groups_role(arch):
    """"owner" when this leg's vendor-neutral host-group archives go to the
    binding cache, "fetch" when the leg takes them from the cache (a hit) and
    never offers its own (HOST_GROUPS_OWNER)."""
    return "owner" if arch == HOST_GROUPS_OWNER else "fetch"


def owner_skip(keys_dir, key, arch):
    """True when KEY is a vendor-neutral build this (non-owner) leg must not
    promote. An unreadable key record is not skipped here: bincache promote
    refuses it on its own (check_upload_row)."""
    import bincache
    if not arch or host_groups_role(arch) == "owner":
        return False
    try:
        fields = json.loads((Path(keys_dir) / (key + ".json")).read_text())
    except (OSError, ValueError):
        return False
    return bincache.vendor_neutral(fields)


def promote(out, creds, arch=""):
    """Promote the run's inbox uploads whose R2 object is the archive a job
    recorded. A leg that does not own the host groups (HOST_GROUPS_OWNER)
    promotes none of its vendor-neutral archives, so the cache only ever
    receives the owner leg's bytes for them."""
    import bincache
    gha = Path(out) / "GHA" / "bincache"
    up = gha / "uploads.tsv"
    if not up.is_file() or not up.read_text().strip():
        return "no uploads"
    want = {}
    for line in (gha / "hot_sha256.tsv").read_text().splitlines() if (gha / "hot_sha256.tsv").is_file() else []:
        k, _, h = line.partition("\t")
        want[k] = h
    good, refused, not_owner = [], [], []
    for row in up.read_text().splitlines():
        parts = row.split("\t")
        if len(parts) != 5:
            continue
        leg, slot, _, key = parts[:4]
        if owner_skip(gha / "keys", key, arch):
            not_owner.append(row)
            continue
        with tempfile.NamedTemporaryFile() as tmp:
            code = bincache.http_get(bincache.presign("GET", f"{bincache.INBOX_PREFIX}/{leg}/{slot}.tar.gz", 600, creds),
                                     tmp.name)
            ok = code == 200 and want.get(key) and sha256(tmp.name) == want[key]
        (good if ok else refused).append(row)
    stage = Path(out) / "GHA" / "promote"
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "keys").mkdir(parents=True)
    (stage / "uploads.tsv").write_text("".join(r + "\n" for r in good))
    for k in (gha / "keys").glob("*.json"):
        shutil.copy2(k, stage / "keys" / k.name)
    env = dict(os.environ, **creds)
    r = subprocess.run([sys.executable, str(ROOT / "tools/bincache.py"), "promote", str(stage)],
                       capture_output=True, text=True, env=env)
    (Path(out) / "GHA" / "promote.log").write_text(
        r.stdout + r.stderr
        + "".join(f"  refused (not the job's archive): {x}\n" for x in refused)
        + "".join(f"  not promoted (host groups belong to the {HOST_GROUPS_OWNER} leg): {x}\n" for x in not_owner))
    lines = r.stdout.strip().splitlines()
    summary = next((x for x in reversed(lines) if x.startswith("BINCACHE PROMOTED")), lines[-1] if lines else "?")
    conflicts = [x.strip() for x in lines if x.strip().startswith("BINCACHE CONFLICT")]
    return (summary + (f"; {len(refused)} refused (bytes not the job's)" if refused else "")
            + (f"; {len(not_owner)} host-group uploads left to the {HOST_GROUPS_OWNER} leg" if not_owner else "")
            + "".join(f"\n  {x}" for x in conflicts))


def verify_host(out, commit):
    """The host producer's output (tools/release_host_build.py build), read-only:
    a complete proof of COMMIT whose staged host bytes are on disk as proved."""
    try:
        proof = json.loads((Path(out) / "host-build-proof.json").read_text())
    except (OSError, ValueError):
        return False, f"no host-build-proof.json under {out}"
    import release_host_build as host
    if (proof.get("schema") not in ("mojolearn.linux.host-build.v1", host.SCHEMA, host.INCREMENTAL_SCHEMA) or proof.get("complete") is not True
            or proof.get("build_exit") != 0 or proof.get("source_commit") != commit):
        return False, "the host proof is not complete, not exit 0 or not of " + commit[:12]
    if proof["schema"] != "mojolearn.linux.host-build.v1":
        try:
            record, directory = host.inspect(out)
            host.validate_bytes(record, directory, proof.get("compiler_sha256"))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return False, "host provenance validation failed: " + str(exc)
    ext = proof.get("host_extension") or {}
    if not ext:
        return False, "the host proof names no binary"
    for name, digest in ext.items():
        if not name.startswith("mojolearn/cpu/"):
            return False, f"the host proof names {name}, outside mojolearn/cpu/"
        p = Path(out) / "set" / name[len("mojolearn/cpu/"):]
        if not p.is_file() or sha256(p) != digest:
            return False, f"{name} is missing or not the proof's bytes"
    return True, f"host {', '.join(sorted(ext))} as proved"


def upload_donor(creds, donor, tag):
    """Pack a retained donor build (<leg>/release-build/build) into R2 for the
    host job: (presigned GET, sha256, object key). The URL is passed once as a
    workflow input, read from the event file by the job and masked there."""
    import bincache
    import tarfile
    donor = Path(donor).resolve()
    if not (donor / "build-provenance.json").is_file() or not (donor / "compile-inputs.json").is_file():
        raise SystemExit(f"--host-donor {donor} is not a release build directory (build-provenance.json, "
                         "compile-inputs.json)")
    key = f"{DONOR_PREFIX}/{tag}.tar.gz"
    with tempfile.TemporaryDirectory() as td:
        arc = Path(td) / "donor.tar.gz"
        # the leg's pinned CUDA tools archive (cuda-tools-*) is not part of the donor contract
        # (release_host_composition.inspect_build): left out, it would be most of the upload
        skip = lambda ti: None if re.fullmatch(r"build/cuda-tools-[^/]*", ti.name) else ti
        with tarfile.open(arc, "w:gz", compresslevel=1) as tf:
            tf.add(str(donor), arcname="build", filter=skip)
            # Restored shard archives retain their original compile receipts.
            # Transport those beside the donor, never relabel a cache hit as
            # a fresh compilation during host composition.
            import release_host_composition as hc
            evidence = hc.shard_evidence_root(donor)
            if evidence:
                for path in sorted(evidence.rglob("*")):
                    rel = path.relative_to(evidence)
                    if path.is_file() and (rel.as_posix() == "assemble/hot_sha256.tsv" or
                            (rel.parts[0] == "shards" and (path.name in ("shard.tsv", "provenance.tsv", "hot_sha256.tsv")
                             or "bincache/keys/" in rel.as_posix()))):
                        tf.add(str(path), arcname="GHA/" + rel.as_posix())
        digest = sha256(arc)
        code = bincache.http_put(bincache.presign("PUT", key, 3600, creds), str(arc))
        if code != 200:
            raise SystemExit(f"could not store the donor build in R2 (HTTP {code})")
    return bincache.presign("GET", key, MAP_HOURS * 3600, creds), digest, key


#: download attempts per artifact, and the exit code of a collector whose run SUCCEEDED but whose artifact could
#: not be downloaded: not a failed leg (release.py relaunches the leg attached to the run, --run-id)
DOWNLOAD_TRIES = 6
DOWNLOAD_PENDING_EXIT = 75


def download(run_id, name, out, failed, conclusion=None):
    """Artifact NAME of the run, moved into OUT (merged into what is there). A failed download is retried up to
    DOWNLOAD_TRIES times with backoff (quota refusals wait for the quota's reset); after that, for a run that
    concluded success the collector exits DOWNLOAD_PENDING_EXIT, never a failed leg (2026-11-13: download timeouts
    and resets under the emptied quota marked succeeded runs' legs failed). A failed run's download is retried only
    for a network or quota error (its artifact may never have been made)."""
    with tempfile.TemporaryDirectory() as td:
        pause = 30
        for attempt in range(1, DOWNLOAD_TRIES + 1):
            shutil.rmtree(td, ignore_errors=True)
            Path(td).mkdir(parents=True, exist_ok=True)
            r = subprocess.run([GH, "run", "download", str(run_id), "-n", name, "-D", td],
                               capture_output=True, text=True)
            if r.returncode == 0:
                break
            err = r.stderr.strip()[-200:]
            # a succeeded run's artifact exists: every failure is retried; a failed run's only on the network/quota
            if attempt == DOWNLOAD_TRIES or (conclusion != "success" and not gh_retryable(r.stderr)):
                names = "; ".join(f"{x[0]} ({x[1]}) {x[5]}" for x in failed) or "none failed"
                if conclusion == "success":
                    say(f"DOWNLOAD PENDING: run {run_id} succeeded but artifact {name} did not download in "
                        f"{DOWNLOAD_TRIES} tries ({err}); the leg is relaunched attached to the run (--run-id)")
                    raise SystemExit(DOWNLOAD_PENDING_EXIT)
                raise SystemExit(f"no artifact {name} from run {run_id} ({err}); failed jobs: {names}")
            wait = rate_limit_wait() if RATE_LIMITED_GH.search(r.stderr) else pause
            pause = min(pause * 2, 600)
            say(f"artifact {name} of run {run_id}: download {attempt}/{DOWNLOAD_TRIES} failed, again in {wait} s: {err}")
            time.sleep(wait)
        src = Path(td) / ("leg" if (Path(td) / "leg").is_dir() else "")
        Path(out).mkdir(parents=True, exist_ok=True)
        for p in sorted(src.iterdir()):
            dest = Path(out) / p.name
            if dest.exists():
                if p.is_dir():
                    shutil.copytree(p, dest, dirs_exist_ok=True, symlinks=True)
                    continue
                dest.unlink()
            shutil.move(str(p), str(dest))


#: a binding log under build_logs/ (bindings/linux/build_sets.sh build_one): <tier>_merged_<group>.log in the
#: merged layout, <tier>_<script stem>.log per binding, adapters.log
_BUILD_LOG = re.compile(r"^(?P<tier>[a-z0-9]+)_(?:(?P<merged>merged)_)?(?P<unit>.+)$")
#: BUILD FAILED lines kept per leg (GHA/build-failures.json) and per unit in a stop message
FAILURE_LINES_PER_UNIT = 3
BUILD_FAILURES = "build-failures.json"


def build_failures(roots, name):
    """THE FAILED BUILDS BY NAME (lane xcc-retire-1, 2026-11-27: what only the release's cross-compile check gave
    before the release stopped running it beside the GitHub legs). Every binding log under ROOTS whose last line
    is build_sets.sh's FAILED, as one line: "BUILD FAILED <vendor>-<arch> <tier> <merged group G | bindings/S.sh>:
    <first compiler error lines>" (its STALLED or TIMEOUT line when the watchdog stopped it). Logs of the same
    unit (a shard's copy and the leg tree's) count once."""
    import compile_watch
    seen, rows = set(), []
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        for f in sorted(root.rglob("build_logs/*.log")):
            try:
                text = f.read_text(errors="replace")
            except OSError:
                continue
            lines = text.strip().splitlines()
            if not lines or "FAILED" not in lines[-1]:
                continue
            m = _BUILD_LOG.match(f.stem)
            if f.stem == "adapters" or not m:
                tier, unit = "-", f.stem
            else:
                tier, unit = m["tier"], (f"merged group {m['unit']}" if m["merged"] else f"bindings/{m['unit']}.sh")
            if (tier, unit) in seen:
                continue
            seen.add((tier, unit))
            stop = [ln for ln in lines if ln.startswith(("STALLED: ", "TIMEOUT after "))]
            first = [ln for ln in (stop[:1] or compile_watch.first_error_lines(text)) if not ln.startswith("end ")]
            first = [re.sub(r"/root/[^/ ]+/", "", ln).strip()[:240] for ln in first][:FAILURE_LINES_PER_UNIT]
            rows.append(f"BUILD FAILED {name} {tier} {unit}: " + (" | ".join(first) or f"see {f}"))
    return rows


def failed_shard_findings(run_id, arch, name, failed, dest):
    """BUILD FAILED lines of a red run's failed shard jobs: each one's report artifact (shard-<arch>-<i>, uploaded
    by its Collect step whatever the build did) into DEST/<i>, then build_failures over them. A shard cancelled by
    fail-fast is a bystander and is not downloaded; a failed shard that left no failed binding log (killed by the
    job bound, a setup step) or whose report does not download is named by its job."""
    rows = []
    for job, conclusion, *_ in failed:
        parts = job.split()
        if len(parts) < 3 or parts[0] != "shard" or parts[1] != name or conclusion == "cancelled":
            continue
        try:
            download(run_id, f"shard-{arch}-{parts[2]}", Path(dest) / parts[2], [], conclusion)
        except SystemExit as exc:
            rows.append(f"BUILD FAILED {name} {job}: {conclusion}, its report did not download ({exc})")
            continue
        found = build_failures([Path(dest) / parts[2]], name)
        rows += found or [f"BUILD FAILED {name} {job}: {conclusion}, no failed binding log (a setup step or the "
                          "job bound; see the job's log)"]
    return rows


def write_build_failures(gha, rows):
    """GHA/build-failures.json: what tools/release.py linux-wait puts in its stop message (leg_build_failures)."""
    Path(gha).mkdir(parents=True, exist_ok=True)
    (Path(gha) / BUILD_FAILURES).write_text(json.dumps(dict(failures=rows), indent=1) + "\n")
    for row in rows:
        say(row)


def leg_build_failures(name, *roots):
    """The BUILD FAILED lines of a failed leg NAME: its GHA/build-failures.json (a GitHub leg) plus the failed
    binding logs of its trees (any backend: cpu-box and gpu-legs keep build_logs/ in the leg tree), once each."""
    rows = []
    for root in roots:
        doc = read_doc(Path(root) / "GHA" / BUILD_FAILURES) if Path(root).is_dir() else {}
        rows += [r for r in (doc.get("failures") or []) if r not in rows]
    named = {r.split(":", 1)[0] for r in rows}
    rows += [r for r in build_failures(roots, name) if r.split(":", 1)[0] not in named]
    return rows


#: the small artifact of a set's GHA records (timings, cache outcomes, the binding-cache uploads the Mac promotes)
#: that the assemble job uploads beside the set's tree (lane fx-pack-offload, 2026-11-19)
RECORDS_ARTIFACT = "release-{name}-gha"
#: GHA/records-only.json: what a --records-only collector collected instead of the tree
RECORDS_ONLY_SCHEMA = "mojolearn.leg-records-only.v1"


def run_artifacts(run_id):
    """The artifact names of RUN_ID (read-only, retried like every gh read)."""
    out = gh_read("api", f"repos/{{owner}}/{{repo}}/actions/runs/{run_id}/artifacts", "--paginate",
                  "--jq", ".artifacts[].name")
    return [x.strip() for x in out.splitlines() if x.strip()]


#: GHA/shard-records.json: the shard records a collector took from the run's shard artifacts
SHARD_RECORDS_SCHEMA = "mojolearn.leg-shard-records.v1"


def successful_shards(gha, arch):
    """The shard numbers (str) of ARCH's successful shard jobs in GHA/jobs.tsv (job name `shard <vendor>-<arch>
    <n> <units>`)."""
    path = Path(gha) / "jobs.tsv"
    found = set()
    for line in path.read_text().splitlines() if path.is_file() else []:
        cells = line.split("\t")
        m = re.match(rf"shard [a-z]+-{re.escape(arch)} (\d+) ", cells[0])
        if m and len(cells) > 1 and cells[1] == "success":
            found.add(m.group(1))
    return found


def complete_shard_records(run_id, arch, gha):
    """EVERY SUCCESSFUL SHARD'S RECORDS IN THE LEG (2026-12-04, lane fix-host-compose). The assemble job's tree
    carries GHA/shards/<n>/ for the shard artifacts that job downloaded; actions/download-artifact with run-id
    listed only the run's 100 newest artifacts, so the cuda-sm_89 leg of e53f127be5 (131 shard jobs) recorded 100
    shards, and the pack's host composition (release_host_composition.inspect_build) found no lender shard for the
    kernel_host group the borrowing legs restored from shard 11. A successful shard job without a GHA/shards/<n>/
    is taken here from its own artifact (shard-<arch>-<n>: shard/<n>/report/, the directory the workflow's leg
    tree copies) and written beside the others, with a receipt GHA/shard-records.json naming the run and shards.
    Records only: the archives stay where the assemble job placed them; nothing is promoted or rebuilt. Returns
    the shard numbers taken."""
    gha = Path(gha)
    shards = gha / "shards"
    have = {p.name for p in shards.iterdir() if p.is_dir()} if shards.is_dir() else set()
    missing = sorted(successful_shards(gha, arch) - have, key=int)
    if not missing:
        return []
    with tempfile.TemporaryDirectory() as td:
        for n in missing:
            name = f"shard-{arch}-{n}"
            dest = Path(td) / name
            gh_read("run", "download", str(run_id), "--name", name, "--dir", str(dest))
            report = dest / "shard" / n / "report"
            if not (report / "shard.tsv").is_file():
                raise SystemExit(f"artifact {name} of run {run_id} holds no shard/{n}/report/shard.tsv")
            shutil.copytree(report, shards / n)
    receipt = gha / "shard-records.json"
    doc = read_doc(receipt)
    taken = sorted(set(doc.get("shards") or []) | set(missing), key=int)
    receipt.write_text(json.dumps(dict(schema=SHARD_RECORDS_SCHEMA, run=str(run_id), arch=arch, shards=taken,
        why="the assemble job's tree lacked these successful shards' records (artifact listing cut at 100)",
        collected_at=dt.datetime.now(dt.timezone.utc).isoformat()), indent=1) + "\n")
    return missing


def cmd_shard_records(a):
    """`shard-records --out <leg dir>`: complete_shard_records for a leg already collected (its GHA/run-id.json
    and GHA/dispatch.json name the run and the set), e.g. before resuming a measurement build's pack."""
    gha = Path(a.out).resolve() / "GHA"
    run = a.run_id or int(read_doc(gha / "run-id.json").get("databaseId") or 0)
    arch = a.arch or read_doc(gha / "dispatch.json").get("arch") or ""
    if not run or not arch:
        raise SystemExit(f"no run id or set under {gha} (pass --run-id and --arch)")
    taken = complete_shard_records(run, arch, gha)
    say(f"shard records: {len(taken)} taken from run {run} ({', '.join(taken) or 'none missing'}); "
        f"{len(successful_shards(gha, arch))} successful shard jobs of {arch}")
    return 0


def records_only_ok(out, commit, defines=""):
    """(ok, why) of a --records-only leg at OUT (tools/release.py RemoteLeg): its GHA/records-only.json names a run
    of COMMIT with DEFINES that concluded success and whose records artifact was collected. The set's tree stays on
    GitHub; the measurement build's pack job (.github/workflows/candidate-pack.yml) downloads and verifies it."""
    doc = read_doc(Path(out) / "GHA" / "records-only.json")
    if doc.get("schema") != RECORDS_ONLY_SCHEMA:
        return False, f"no records-only receipt in {Path(out) / 'GHA'}"
    if doc.get("source_commit") != commit or (doc.get("defines") or "") != (defines or ""):
        return False, "the records-only receipt is of another commit or other defines"
    if doc.get("conclusion") != "success" or not str(doc.get("run") or "").isdigit():
        return False, f"the run {doc.get('run')} did not conclude success"
    return True, f"run {doc['run']} succeeded; its tree stays on GitHub for the pack job"


def run_modes(text):
    """The release modes the box builds: --modes, else MOJOLEARN_RELEASE_MODES
    (release.py sets it for every leg), else the release's default, identical."""
    import release_modes
    try:
        return release_modes.parse_modes(text or os.environ.get(release_modes.ENV) or "identical")
    except ValueError as exc:
        raise SystemExit(str(exc))


def write_run_id(gha, run, attached=False, source_commit=None, defines=None):
    """GHA/run-id.json: the producer run of this leg, written the moment it is
    known (before the wait). A collector that dies while the run goes on leaves
    it, so release.py reads that run's state instead of guessing (0.8.64: the
    sm_89 leg's begun compile runs stayed open after run 41364664603 failed)."""
    (gha / "run-id.json").write_text(json.dumps(dict(
        databaseId=run.get("databaseId"), url=run.get("url"), displayTitle=run.get("displayTitle"),
        headSha=run.get("headSha"), attached=attached, source_commit=source_commit, defines=defines or None,
        recorded_at=dt.datetime.now(dt.timezone.utc).isoformat()), indent=1) + "\n")


DEFINE_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(=[A-Za-z0-9_.+-]*)?")


def normalize_defines(text):
    """The MOJOLEARN_BUILD_DEFINES spelling (NAME=V,NAME2; bindings/build_defines.sh) of TEXT, given either way:
    `NAME=V,NAME2` or `-D NAME=V -D NAME2`. Sorted by name, so one define set has one spelling (one candidate
    label, one cache key). Empty for none; a malformed entry or a name given twice is refused."""
    text = (text or "").strip()
    if not text:
        return ""
    if text.startswith("-D"):
        parts = text.split()
        if len(parts) % 2 or any(flag != "-D" for flag in parts[0::2]):
            raise SystemExit(f"--defines: write '-D NAME=V -D NAME2', not {text!r}")
        entries = parts[1::2]
    else:
        entries = [e for e in text.split(",") if e]
    bad = [e for e in entries if not DEFINE_RE.fullmatch(e)]
    if bad:
        raise SystemExit(f"--defines: not NAME or NAME=VALUE: {', '.join(bad)}")
    names = [e.split("=", 1)[0] for e in entries]
    if len(set(names)) != len(names):
        raise SystemExit(f"--defines: a name is given twice: {text!r}")
    return ",".join(sorted(entries, key=lambda e: e.split("=", 1)[0]))


def read_doc(path):
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def drop_r2(creds, keys):
    """Delete the run's R2 objects (URL map, host donor) after a successful collection; a failed delete only
    leaves an object whose presigned URLs expire."""
    if not creds or not keys:
        return
    import bincache
    for key in keys:
        try:
            bincache.r2_request(creds, "DELETE", key)
        except Exception:  # glue: a leftover object expires with its URLs
            pass


def succeeded_run(gha, commit, defines=""):
    """The run GHA/run-id.json names when that run built COMMIT with DEFINES and concluded success, else None:
    such a leg is collected again by --run-id, never dispatched again (release.py launch_detached; 2026-11-13: legs
    whose runs succeeded were marked failed by the quota refusals and rebuilt from scratch). The commit and defines
    come from run-id.json, else the dispatch.json of the same run; a leg that records neither is not attached."""
    rid = read_doc(Path(gha) / "run-id.json")
    disp = read_doc(Path(gha) / "dispatch.json")
    run_id = rid.get("databaseId")
    if not (isinstance(run_id, int) or (isinstance(run_id, str) and run_id.isdigit())):
        return None
    source = rid.get("source_commit") or disp.get("source_commit")
    built = rid["defines"] if "defines" in rid else disp.get("defines")
    if source != commit or (built or "") != (defines or ""):
        return None
    try:
        view = json.loads(gh_read("run", "view", str(run_id), "--json", "status,conclusion,displayTitle"))
    except (RuntimeError, ValueError):
        return None
    if disp.get("tag") and not rid.get("attached") and disp["tag"] not in (view.get("displayTitle") or ""):
        return None
    if view.get("status") == "completed" and view.get("conclusion") == "success":
        return int(run_id)
    return None


def cmd_run(a):
    if not re.fullmatch(r"[0-9a-f]{40}", a.commit):
        raise SystemExit("--commit must be a full 40-hex SHA")
    if not a.arch and not a.host:
        raise SystemExit("--arch and/or --host is required")
    if a.compile_groups and (not a.arch or a.host or a.host_donor):
        raise SystemExit("--compile-groups requires one --arch and no host producer/donor")
    if a.reuse_host_groups and not a.host:
        raise SystemExit("--reuse-host-groups requires --host")
    if a.records_only and (not a.arch or a.host or a.compile_groups):
        raise SystemExit("--records-only is a measurement build's collector of one --arch set (no host, no "
                         "--compile-groups)")
    if a.arch and a.arch not in ARCHS:
        raise SystemExit(f"--arch must be one of {' '.join(ARCHS)}")
    if a.host and not a.arch and not a.host_donor and not a.run_id:
        raise SystemExit("--host without --arch needs --host-donor DIR (a retained <leg>/release-build/build)")
    modes = run_modes(a.modes)
    defines = normalize_defines(a.defines)
    if defines and a.compile_groups:
        raise SystemExit("--defines builds a candidate set; it takes no --compile-groups")
    if a.skip_units and (not defines or not a.arch or a.host):
        raise SystemExit("--skip-units is a B arm's (--defines) on one --arch with no host producer")
    if a.host_groups_from and (not a.predict_skips or a.arch == HOST_GROUPS_OWNER):
        raise SystemExit(f"--host-groups-from is a non-owner leg's (not {HOST_GROUPS_OWNER}) with --predict-skips")
    if a.predict_skips and (defines or a.skip_units or not a.arch or a.host or a.compile_groups or a.no_bincache
                            or not a.source_tree):
        raise SystemExit("--predict-skips is a measurement build's A set (no --defines, --skip-units, --host or "
                         "--compile-groups) on one --arch with the binding cache and its --source-tree")
    vendor = ARCHS.get(a.arch)
    name = f"{vendor}-{a.arch}" if a.arch else None
    out = Path(a.out).resolve()
    if out.exists() and any(out.iterdir()) and not a.run_id:
        raise SystemExit(f"{out} exists and is not empty")
    gha = out / "GHA"
    gha.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    creds = None
    if not a.no_bincache or a.host_donor:
        try:
            creds = read_creds()
        except (OSError, SystemExit) as exc:
            if a.host_donor:
                raise SystemExit(f"--host-donor goes to the run through R2 and needs credentials ({exc})")
            raise SystemExit(f"no R2 credentials for the binding cache ({exc}); --no-bincache builds without it")
    # every AMD set (gfx942, the opt-in gfx950): the same compiler's AMDGPU codegen, not shown reproducible
    if a.no_bincache and vendor == "hip" and not a.allow_cold_amd:
        raise SystemExit(f"{a.arch} without the binding cache would ship bytes no later build reproduces "
                         "(gfx942 codegen varies run to run); pass --allow-cold-amd to build it anyway")
    cleanup = []
    if a.run_id:
        run = json.loads(gh_read("run", "view", str(a.run_id), "--json", "databaseId,displayTitle,headSha,url"))
        say(f"attached to run {a.run_id} ({run.get('url')})")
        # the R2 objects of the dispatch that made this run (release.py copies its dispatch.json here on an
        # attach): dropped once this collection succeeds, as the dispatching collector would have
        prior = read_doc(gha / "dispatch.json")
        if prior.get("tag") and prior["tag"] in (run.get("displayTitle") or ""):
            cleanup = list(prior.get("r2_objects") or [])
        write_run_id(gha, run, attached=True, source_commit=a.commit, defines=defines)
    else:
        branch, head = tooling_ref(a.ref, a.tooling_sha)
        tag = f"gha-{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{os.urandom(3).hex()}"
        map_url = donor_url = donor_sha = ""
        jobs_per_set = max(a.shards + 1, MERGED_JOBS_PER_SET)
        want, listing, host_run = (), None, ""
        if a.predict_skips and creds:
            skip, keys, listing, entries = predicted_skips(a, creds, modes)
            if a.host_groups_from and entries:
                # THE HOST GROUPS ONCE PER BUILD: the owner leg compiles them; this leg's assemble job takes its
                # archives (the workflow's host_groups_run). Without the owner's run every host group stays here.
                owner = owner_run(a.host_groups_from, a.commit)
                if owner:
                    hosts = [e for e in entries if unit_tier(e) == "host"]
                    skip = sorted(set(skip) | set(hosts))
                    host_run = f"{owner}:{HOST_GROUPS_OWNER}"
                    say(f"group cache plan: {len(hosts)} host groups from the {HOST_GROUPS_OWNER} leg's run {owner}")
            want = [keys[e] for e in skip if e in keys]
            if skip:
                a.skip_units = " ".join(skip)
        if creds and not a.no_bincache and a.arch:
            map_url, map_key, n_get = mint_map(creds, jobs_per_set, 1, tag, want_keys=want, listing=listing)
            cleanup.append(map_key)
            say(f"binding cache map: partition {partition()}, {n_get} objects, "
                f"{jobs_per_set * SLOTS_PER_JOB} upload slots, valid {MAP_HOURS} h")
        if a.host_donor:
            donor_url, donor_sha, donor_key = upload_donor(creds, a.host_donor, tag)
            cleanup.append(donor_key)
            say(f"host donor {a.host_donor}: sha256 {donor_sha[:16]}.., valid {MAP_HOURS} h")
        sets = " ".join(x for x in (a.arch, "host" if a.host else "") if x)
        wid = workflow_id()
        # Written BEFORE the dispatch: a collector killed between here and
        # find_run leaves the tag, so tools/release_stopped_producers.py can
        # tell "never dispatched" from "dispatched, run unknown" by listing.
        (gha / "dispatch-intent.json").write_text(json.dumps(dict(
            tag=tag, branch=branch, source_commit=a.commit, arch=a.arch, host=a.host,
            intended_at=dt.datetime.now(dt.timezone.utc).isoformat()), indent=1) + "\n")
        gh("workflow", "run", wid, "--ref", branch, "-f", f"commit={a.commit}", "-f", f"sets={sets}",
           "-f", f"shards={a.shards}", "-f", f"jobs={a.jobs}", "-f", f"tag={tag}", "-f", f"map_url={map_url}",
           "-f", f"modes={' '.join(modes)}", "-f", f"host_donor_url={donor_url}",
           "-f", f"host_donor_sha256={donor_sha}", "-f", f"compile_groups={a.compile_groups}",
           "-f", f"reuse_host_groups={'true' if a.reuse_host_groups else 'false'}",
           # only when set: a workflow ref without the `defines` input still takes every release dispatch
           *(["-f", f"defines={defines}"] if defines else []),
           *(["-f", f"skip_units={a.skip_units}"] if a.skip_units else []),
           *(["-f", f"host_groups_run={host_run}"] if host_run else []))
        (gha / "dispatch.json").write_text(json.dumps(dict(
            tag=tag, branch=branch, tooling_commit=head, recorded_tooling=a.tooling_sha or None, source_commit=a.commit, arch=a.arch, host=a.host,
            modes=list(modes), shards=a.shards, jobs=a.jobs, bincache=bool(map_url), host_donor=a.host_donor or None,
            host_donor_sha256=donor_sha or None, r2_objects=cleanup, compile_groups=a.compile_groups,
            reuse_host_groups=a.reuse_host_groups, defines=defines or None, skip_units=a.skip_units or None,
            dispatched_at=dt.datetime.now(dt.timezone.utc).isoformat()), indent=1) + "\n")
        run = find_run(tag, branch, wid)
        say(f"dispatched {run['url']}")
        if run.get("headSha") != head:
            raise SystemExit(f"the run is at {run.get('headSha')}, this checkout at {head}")
        a.run_id = run["databaseId"]
        write_run_id(gha, run, source_commit=a.commit, defines=defines)
    # The binding-cache map and the host donor stay in R2 until this collection succeeds (drop_r2 below): a
    # collector that dies while the run goes on must not take them from its pending jobs (2026-11-13: a crashed
    # collector's cleanup deleted the map and the run's assemble job failed HTTP 404 on "Binding-cache map").
    # Left behind, their presigned URLs expire after MAP_HOURS and the next dispatch of the leg overwrites the map.
    view = wait_run(a.run_id, a.timeout_min, a.poll)
    rows = []
    for j in view.get("jobs") or []:
        rows.append((j.get("name", ""), j.get("conclusion") or j.get("status"), j.get("startedAt"),
                     j.get("completedAt"), seconds(j.get("startedAt"), j.get("completedAt")), j.get("url", "")))
    (gha / "jobs.tsv").write_text("".join("\t".join(str(x) for x in r) + "\n" for r in rows))
    (gha / "run.json").write_text(json.dumps(view, indent=1) + "\n")
    failed = [r for r in rows if r[1] not in ("success", "skipped")]
    findings = []
    if failed and a.arch:
        # THE FAILED BUILDS BY NAME, before any download that a red run cannot satisfy (lane xcc-retire-1)
        findings = failed_shard_findings(a.run_id, a.arch, name, failed, out / "failed-shards")
        write_build_failures(gha, findings)
    if a.compile_groups:
        # These archives qualify only their actual compilation. They are not
        # a complete set, an assembled build proof or an installed/runtime pass.
        dest = out / "shard-artifacts"
        dest.mkdir(exist_ok=True)
        gh_read("run", "download", str(a.run_id), "--pattern", f"shard-{a.arch}-*", "--dir", str(dest))
        download(a.run_id, "plan", gha / "plan", failed, view.get("conclusion"))
        plan = json.loads((gha / "plan" / "plan.json").read_text())
        expected = [r for r in plan["matrix"]["include"] if r["arch"] == a.arch]
        if not plan.get("compile_only") or plan.get("compile_groups") != a.compile_groups or not expected:
            raise SystemExit("compile-only collection does not match the dispatched plan")
        archives = sorted(str(p.relative_to(out)) for p in dest.rglob("*.tar.gz"))
        ok = not failed and view.get("conclusion") == "success" and len(archives) >= len(expected)
        summary = dict(run=a.run_id, source_commit=a.commit, status="retained" if ok else "incomplete",
                       compilation_only=True, complete_build=False, runtime_qualified=False,
                       expected_groups=[r["only"] for r in expected], archives=archives, failed_jobs=failed)
        (gha / "compile-only.json").write_text(json.dumps(summary, indent=2) + "\n")
        message = f"COMPILE ONLY: {len(archives)} archives retained for {len(expected)} groups; no complete-build or runtime claim"
        (gha / "summary.txt").write_text(message + "\n")
        say(message)
        if ok:
            drop_r2(creds, cleanup)
        return 0 if ok else 1
    lines = [f"run {view.get('url')} {view.get('conclusion')}"]
    ok = True
    tree = bool(a.arch)
    if a.arch and a.records_only and view.get("conclusion") == "success" and not failed:
        # RECORDS ONLY (lane fx-pack-offload, 2026-11-19): a measurement build packs on GitHub
        # (.github/workflows/candidate-pack.yml downloads, verifies and packs the trees there), so this collector
        # takes only the set's GHA records: the binding-cache uploads it promotes below and the timings. A failed
        # run, or a run of a workflow ref without the records artifact, downloads the whole tree as before (its
        # build logs name the first error; the old ref has nothing smaller).
        records = RECORDS_ARTIFACT.format(name=name)
        if records in run_artifacts(a.run_id):
            download(a.run_id, records, gha, failed, view.get("conclusion"))
            (gha / "records-only.json").write_text(json.dumps(dict(
                schema=RECORDS_ONLY_SCHEMA, run=str(a.run_id), source_commit=a.commit, defines=defines or None,
                conclusion=view.get("conclusion"), artifact=records, tree=f"release-{name}",
                collected_at=dt.datetime.now(dt.timezone.utc).isoformat()), indent=1) + "\n")
            lines.append(f"TREE ON GITHUB: artifact release-{name} of run {a.run_id} (records only here; the pack "
                         "job downloads and verifies the tree)")
            tree = False
        else:
            say(f"run {a.run_id} has no {records} artifact (a workflow ref before it): downloading the whole tree")
    if tree:
        download(a.run_id, f"release-{name}", out, failed, view.get("conclusion"))
        good, why = verify_tree(out / name / "release-build", vendor, a.arch, a.commit)
        ok &= good
        lines.append(("TREE OK: " if good else "TREE REFUSED: ") + why)
        if failed or not good:
            # the assemble job's own failed builds (it compiles what no shard delivered)
            more = [r for r in build_failures([out / name], name) if r not in findings]
            if more:
                findings += more
                write_build_failures(gha, findings)
        if a.records_only and view.get("conclusion") == "success" and not failed and good:
            (gha / "records-only.json").write_text(json.dumps(dict(
                schema=RECORDS_ONLY_SCHEMA, run=str(a.run_id), source_commit=a.commit, defines=defines or None,
                conclusion=view.get("conclusion"), artifact=f"release-{name}", tree=f"release-{name}",
                collected_at=dt.datetime.now(dt.timezone.utc).isoformat()), indent=1) + "\n")
    if a.arch and view.get("conclusion") == "success" and not failed:
        # the leg's records hold every successful shard (the host composition binds a borrowed host group to the
        # owner's shard by these records); a run of a workflow ref before 2026-12-04 may lack some
        taken = complete_shard_records(a.run_id, a.arch, gha)
        if taken:
            lines.append(f"SHARD RECORDS: {len(taken)} shards the assemble job's tree lacked, taken from their "
                         f"artifacts ({', '.join(taken)})")
    if a.host:
        download(a.run_id, "host-build", out / "host-build", failed, view.get("conclusion"))
        good, why = verify_host(out / "host-build", a.commit)
        ok &= good
        lines.append(("HOST OK: " if good else "HOST REFUSED: ") + why)
    wall = int(time.time() - t0)
    lines[0] += f" wall_seconds={wall}"
    lines[1:1] = [f"  {r[0]}: {r[1]} {r[4]}s" for r in rows]
    if failed:
        lines.append("FAILED JOBS: " + "; ".join(f"{x[0]} ({x[1]}) {x[5]}" for x in failed))
    lines += findings
    if a.arch:
        lines.append(group_cache_line(out, gha, name))
    if ok and creds and a.arch and not a.no_bincache:
        lines.append("binding cache: " + promote(out, creds, a.arch))
    if ok:
        lines += next_steps(out, name if tree or not a.arch else None, a)
        drop_r2(creds, cleanup)
    (out / "wall.txt").write_text(f"wall_seconds={wall} run={a.run_id} conclusion={view.get('conclusion')}\n")
    (gha / "summary.txt").write_text("\n".join(lines) + "\n")
    for line in lines:
        say(line)
    return 0 if ok else 1


def predicted_skips(a, creds, modes):
    """(skip entries, {entry: predicted key}, partition listing, merged entries) of an A set's leg
    (tools/group_reuse.py): every merged group of --source-tree's plan (plan_set, as the plan job computes it) whose
    key, predicted from the newest earlier leg of --arch under --records-root, is in the R2 partition. A failure to
    predict is printed and plans no skip: the leg then runs as before, every group in its shard job."""
    import bincache
    import group_reuse
    try:
        ps = plan_set(a.source_tree, modes)
        if not ps["merged"]:
            say("group cache plan: per-binding layout, no prediction")
            return [], {}, None, []
        entries = [e for e, _ in ps["builds"] if is_merged(e)]
        listing = bincache.list_objects(creds, f"{bincache.OBJECT_PREFIX}/{partition()}/")
        plan = group_reuse.skip_plan(a.source_tree, a.arch, entries,
                                     group_reuse.stored_keys(listing, partition()), a.records_root or [])
    except (Exception, SystemExit) as exc:
        say(f"group cache plan: no prediction ({type(exc).__name__}: {str(exc)[:200]}); every group gets a shard job")
        return [], {}, None, []
    say(group_reuse.plan_line(plan))
    for line in group_reuse.why_lines(plan):
        say(line)
    return plan["skip"], plan["keys"], listing, entries


#: how long a non-owner leg waits for the owner leg's run to be dispatched (both legs start together)
OWNER_WAIT_SECONDS = 900


def owner_run(owner_out, commit, wait=OWNER_WAIT_SECONDS, pause=10):
    """The run id of the owner leg of this build (its GHA/run-id.json under OWNER_OUT, written once its dispatch is
    found), for the same source commit and no defines; None after WAIT seconds (this leg then compiles its own host
    groups, as before)."""
    path = Path(owner_out) / "GHA" / "run-id.json"
    deadline = time.time() + wait
    while True:
        doc = read_doc(path)
        if doc.get("databaseId") and doc.get("source_commit") == commit and not doc.get("defines"):
            return int(doc["databaseId"])
        if time.time() > deadline:
            say(f"group cache plan: no owner run at {path} after {wait} s; this leg compiles its host groups")
            return None
        time.sleep(pause)


def group_cache_line(out, gha, name):
    """THE LEG'S CACHE LINE (tools/group_reuse.py cache_counts) from the shards' and the assemble job's bincache
    provenance.tsv in the records (GHA/shards/*/bincache, GHA/assemble), else in a downloaded tree."""
    import group_reuse
    shards = sorted(Path(gha).glob("shards/*/bincache/provenance.tsv"))
    assemble = [p for p in (Path(gha) / "assemble" / "provenance.tsv",
                            Path(out) / (name or "") / "release-build" / "build" / "bincache" / "provenance.tsv")
                if name and p.is_file()][:1]
    return group_reuse.cache_line(group_reuse.cache_counts(shards, assemble))


def next_steps(out, name, a):
    """The verified artifacts' hand-off: the Linux packer for a fresh set, the
    retained composition for a host built against a donor."""
    rows = ["NEXT (docs/RELEASE_CHECKLIST.md section 3):"]
    if name:
        b = out / name / "release-build" / "build"
        rows.append(f"  pack: --set {b / 'sets' / ARCHS[a.arch]} --build-proof {b / 'build-provenance.json'}")
    if a.host:
        donor = a.host_donor or (str(out / name / "release-build" / "build") if name else "<donor build>")
        rows.append(f"  compose: python3 tools/retained_release_composition.py --device-build <retained leg>/release-build/build"
                    f" --host-build {out / 'host-build'} --source-root <frozen checkout> --compiler-sha256 "
                    f"<compile-inputs.json compiler_sha256> --out <assembled leg>   (host donor: {donor})")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--src", required=True)
    p.add_argument("--sets", required=True, help="device sets (sm_89 sm_80 gfx942) and/or host")
    p.add_argument("--shards", type=int, default=6, help="per-binding layout: shard jobs per set "
                   "(merged: one shard per merged compile, whatever this says)")
    p.add_argument("--modes", default="", help="the release modes (MOJOLEARN_RELEASE_MODES); empty: "
                   "build_sets.sh's default tiers")
    p.add_argument("--host-donor", action="store_true", help="the dispatch carries host_donor_url")
    p.add_argument("--compile-groups", default="", help="compile only: device, or exact merged shard entries")
    p.add_argument("--skip-units", default="", help="merged shard entries with no shard job: a B arm's units "
                   "whose bytes are its base build's (tools/release_reuse.py unit_plan); assembly still runs")
    p.add_argument("--json")
    p.add_argument("--github-output")
    p.set_defaults(fn=cmd_plan)
    p = sub.add_parser("estimate")
    p.add_argument("--src", default=str(ROOT))
    p.add_argument("--sets", default="sm_89 sm_80 gfx942 host")
    p.add_argument("--shards", type=int, default=6)
    p.add_argument("--modes", default="identical")
    p.set_defaults(fn=cmd_estimate)
    p = sub.add_parser("layout")
    p.add_argument("--commit", required=True)
    p.add_argument("--planner", action="store_true")
    p.set_defaults(fn=cmd_layout)
    p = sub.add_parser("job-map")
    p.add_argument("--event")
    p.add_argument("--dest", required=True)
    p.add_argument("--set-index", type=int, required=True)
    p.add_argument("--job", type=int, required=True, help="the shard index, or JOBS_PER_SET - 1 for the assemble job")
    p.add_argument("--jobs-per-set", type=int, required=True)
    p.add_argument("--leg", default="")
    p.add_argument("--github-output")
    p.set_defaults(fn=cmd_job_map)
    p = sub.add_parser("donor")
    p.add_argument("--event", required=True)
    p.add_argument("--dest", required=True)
    p.add_argument("--github-output")
    p.set_defaults(fn=cmd_donor)
    p = sub.add_parser("run")
    p.add_argument("--commit", required=True)
    p.add_argument("--arch", default="", help="one device set: " + " ".join(ARCHS))
    p.add_argument("--host", action="store_true", help="also run the host producer (tools/release_host_build.py)")
    p.add_argument("--host-donor", default="", help="a retained <leg>/release-build/build as the host's runtime "
                   "donor (default: this run's --arch set)")
    p.add_argument("--modes", default="", help="release modes (default: MOJOLEARN_RELEASE_MODES, else identical)")
    p.add_argument("--out", required=True)
    p.add_argument("--ref", default="", help="the pushed branch holding this checkout's HEAD (default: the current branch)")
    p.add_argument("--shards", type=int, default=6)
    p.add_argument("--jobs", type=units_at_once, default="auto",
                   help="units compiled at once per runner, one compiler thread each (MOJOLEARN_BUILD_JOBS; "
                        "default auto: the runner's cores)")
    p.add_argument("--no-bincache", action="store_true",
                   help="no R2: the runners reuse their actions/cache hot archives instead")
    p.add_argument("--allow-cold-amd", action="store_true")
    p.add_argument("--compile-groups", default="", help="retain only selected compilation archives; no assembly")
    p.add_argument("--reuse-host-groups", action="store_true", help="host producer compiles only changed groups against donor")
    p.add_argument("--skip-units", default="", help="shard entries the run does not compile in shard jobs (a B arm's "
                   "units its base build already compiled; the assemble job takes them from the binding cache)")
    p.add_argument("--defines", default="", help="candidate build defines (NAME=V,NAME2 or '-D NAME=V -D NAME2'): "
                   "the workflow's `defines`, MOJOLEARN_BUILD_DEFINES in every compile (tools/release.py candidate)")
    p.add_argument("--records-only", action="store_true", help="a measurement build packed on GitHub "
                   "(.github/workflows/candidate-pack.yml): collect the set's GHA records (release-<set>-gha) and "
                   "promote its binding-cache uploads; the tree stays on GitHub (a failed run downloads it)")
    p.add_argument("--predict-skips", action="store_true", help="a measurement build's A set: no shard job for a "
                   "merged group whose key, predicted on this Mac (tools/group_reuse.py), is in R2; the assemble job "
                   "places it from the cache by its real key, or compiles it there when the prediction was wrong")
    p.add_argument("--source-tree", default="", help="--predict-skips: a checkout of --commit (the measurement "
                   "build's source worktree)")
    p.add_argument("--records-root", action="append", default=[], help="--predict-skips: a measurement-build work "
                   "root whose earlier legs' GHA/bincache/keys give the leg half of the keys (repeatable)")
    p.add_argument("--host-groups-from", default="", help="--predict-skips, a leg that does not own the host groups: "
                   f"the owner ({HOST_GROUPS_OWNER}) leg's --out of this build; its run compiles the host groups and "
                   "this leg's assemble job takes their archives")
    p.add_argument("--run-id", type=int, default=0, help="attach to this run instead of dispatching")
    p.add_argument("--tooling-sha", default="", help="the tooling sha a measurement build recorded at its first "
                   "launch: a moved --ref is accepted while it holds this sha with the same route files")
    p.add_argument("--timeout-min", type=int, default=420)
    p.add_argument("--poll", type=int, default=60)
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("shard-records", help="take the successful shards' records a collected leg lacks from "
                       "their artifacts (read-only on GitHub)")
    p.add_argument("--out", required=True, help="the leg's --out (holds GHA/)")
    p.add_argument("--run-id", type=int, default=0, help="default: GHA/run-id.json")
    p.add_argument("--arch", default="", help="default: GHA/dispatch.json")
    p.set_defaults(fn=cmd_shard_records)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
