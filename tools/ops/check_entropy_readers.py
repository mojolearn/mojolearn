#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""ENTROPY READERS: no file of the core reads entropy or a clock, or draws a new seed for a missing one, unless it is
listed here with the reason.

    python3 tools/ops/check_entropy_readers.py

WHY (Andrew, 2026-12-22: "defaults should be deterministic for preserving bitwise identity across gpu and cpu vendors by
default except for select testing functions where randomness is the point of the function. even seeds for most functions
should be deterministic."; AGENTS.md "Defaults are deterministic"). In one week seven public functions came to draw a
new seed on every unseeded call, two of them in no table, and one kernel's plan was whichever ran fastest that minute.
  entropy   reads the operating system's entropy or the standard library's random numbers (`ENTROPY`)
  splitter  names SEED_NONE_SPLITTER, the one group of core/seed_none.mojo whose missing seed is new at each call: a
            new file here needs Andrew's word (`SPLITTER`)
  clock     reads a clock (`CLOCK`): a timing that is printed or answered as a time, a deadline, a name. A clock never
            chooses a route, a plan or a number
This is about MOJO sources and what decides an answer. It is not the Python source guards AGENTS.md retired on
2026-11-10 (counts of Python in the runtime), and it counts nothing.

src/ only; checks, tests, benches, experiments and seam checks apart. Comments and docstrings are not read. A listed file
that no longer reads what it is listed for is stale and fails, so the lists only shrink by themselves.

Parallel plan: one file a unit, over the host's cores (seconds)."""
import concurrent.futures
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
APART = {"checks", "tests", "bench", "experiments", "seams", "sabotage"}

ENTROPY = {
    "core/seed_none.mojo": "the one reader (`os_entropy_bytes`)",
    "core/verify_documents.mojo": "the verify commitment's nonce, which must be random",
}

SPLITTER = {
    "core/seed_none.mojo": "the group table",
    "model_selection/split_member.mojo": "the KFold, ShuffleSplit and Repeated* families, check_cv, ParameterSampler",
    "model_selection/msel_fn_entry.mojo": "train_test_split",
    "model_selection/msel_cv_entry.mojo": "learning_curve, permutation_test_score",
    "conformal/conformal_member.mojo": "the cross-conformal folds, the include_last_label='randomized' sets",
    "conformal/fn_entry.mojo": "conformal_folds, split_conformal_set(include_last_label='randomized')",
}

_PRINTED = "stage times printed under a profiling define or switch, off by default"
_ANSWERED = "a time answered or recorded as a time"
CLOCK = {
    "autograd/hf_catalog_verify.mojo": _ANSWERED,
    "autograd/kernels/mamba3.mojo": _PRINTED,
    "autograd/kernels/mamba3_prefill.mojo": _PRINTED,
    "autograd/ops_api.mojo": "the program trace's times",
    "autograd/partition_runtime.mojo": _ANSWERED,
    "autograd/program_entries.mojo": _ANSWERED,
    "autograd/rules_mamba3.mojo": _PRINTED,
    "cluster/impl/detail/kmeans.mojo": _PRINTED,
    "core/bounded_loop.mojo": _PRINTED,
    "core/fit_loop_clock.mojo": "fit_loop_, the documented loop time",
    "core/host_lanes.mojo": _PRINTED,
    "core/host_parallel_check.mojo": "a check program",
    "core/member_set_run.mojo": "fit times",
    "core/multi_gpu_evidence.mojo": "the evidence record's start and end",
    "core/native_posix_transport_run.mojo": "socket deadlines",
    "core/operation_lock.mojo": "a lock's timeout",
    "core/step_phase.mojo": _PRINTED,
    "core/verify_run.mojo": "each verify test's time and the peer wait's deadline",
    "dbscan/impl/brute_edge_free.mojo": _PRINTED,
    "dbscan/impl/edge_free.mojo": _PRINTED,
    "dbscan/impl/runner.mojo": _PRINTED,
    "dbscan/phase_main.mojo": "a timing program",
    "ensemble/forest_inference_model.mojo": _PRINTED,
    "ensemble/instruments.mojo": _PRINTED,
    "ensemble/launch_clock.mojo": _PRINTED,
    "extratrees/impl/decisiontree/batched_levelalgo/builder.mojo": _PRINTED,
    "gaussian_process/classifier.mojo": _PRINTED,
    "gbdt/gpu_lib/gpu_profiler.mojo": _PRINTED,
    "gbdt/methods/greedy_subsets_searcher/depthwise_stage_times.mojo": _PRINTED,
    "gemm/linalg_native.mojo": _PRINTED,
    "hdbscan/impl/cluster/detail/single_linkage.mojo": _PRINTED,
    "hdbscan/impl/runner.mojo": _PRINTED,
    "hierarchy/impl/cluster/detail/fast_boruvka.mojo": _PRINTED,
    "isolation_forest/estimator.mojo": "the resident store's per-process token, never saved and never answered",
    "isolation_forest/iforest_host_impl.mojo": "the resident store's per-process token, never saved and never answered",
    "kernel_methods/estimator.mojo": _PRINTED,
    "kernel_methods/impl/kernel_ridge/kernel_ridge.mojo": _PRINTED,
    "mamba/host/mamba3_prefill_chain.mojo": _PRINTED,
    "mamba/impl/mamba_shell_impl.mojo": _PRINTED,
    "mamba/impl/modules/mamba3.mojo": _PRINTED,
    "mamba/impl/ops/mamba3_siso.mojo": _PRINTED,
    "model_selection/msel_cv_entry.mojo": "learning_curve's fit_times (return_times) of exploit_incremental_learning; nothing "
                                          "else reads them",
    "model_selection/msel_search_run.mojo": "mean_fit_time and its neighbours",
    "mojo_api/cross_language/cross_language.mojo": "a scratch directory's name",
    "neighbors/estimator.mojo": _PRINTED,
    "neighbors/impl/detail/fast_mma_knn.mojo": _PRINTED,
    "neighbors/impl/detail/fast_topk_knn.mojo": _PRINTED,
    "neighbors/impl/detail/knn_brute_force.mojo": _PRINTED,
    "neighbors/neighbors_knn_run.mojo": _PRINTED,
    "recipe/check_entry.mojo": _ANSWERED,
    "recipe/recipe_run_entry.mojo": "the record's date",
    "sequence/exec.mojo": _PRINTED,
    "sequence/exec_device.mojo": _PRINTED,
    "sequence/execution_profile.mojo": _PRINTED,
    "tokenizer/lm_corpus_files_run.mojo": "elapsed times in the corpus record and a partial directory's name",
    "training/byte_lm.mojo": _PRINTED,
    "training/byte_lm_binding_impl.mojo": _PRINTED,
    "training/byte_lm_logits.mojo": _PRINTED,
    "training/byte_lm_session_ops.mojo": _PRINTED,
    "training/byte_lm_stateless_run.mojo": _PRINTED,
    "training/estimator.mojo": _PRINTED,
    "transformer/impl/llama/fused_attention.mojo": _PRINTED,
    "transformer/impl/llama/modeling_llama.mojo": _PRINTED,
    "transformer/transformer_binding_impl.mojo": _PRINTED,
    "x_ann/stage_timer.mojo": _PRINTED,
    "x_ann/tsne_device.mojo": _PRINTED,
    "x_cluster/agglo.mojo": _PRINTED,
    "x_cluster/device_ops.mojo": _PRINTED,
    "x_decomp/mcd_fast.mojo": _PRINTED,
    "x_linear/witness.mojo": "the Apple launch witness's start word, compared for equality only",
    "x_metrics/device.mojo": _PRINTED,
    "x_prep/device.mojo": _PRINTED,
    "sequence/verify_late_writer.mojo": "verify only: sizes the late writer's delay on the GPU at hand; the test judges content, never the time",
}

RULES = {
    "entropy": (ENTROPY, re.compile(r'\bstd\.random\b|\bos_entropy_bytes\b|\[\s*"(?:getentropy|getrandom|arc4random\w*|s?rand(?:om)?|rand_r)"'
                                    r'|"/dev/u?random"')),
    "splitter": (SPLITTER, re.compile(r"\bSEED_NONE_SPLITTER\b")),
    "clock": (CLOCK, re.compile(r'\b(?:std\.time|perf_counter(?:_ns)?|global_perf_counter_ns|monotonic\s*\(\s*\))'
                                r'|\[\s*"(?:clock_gettime(?:_nsec_np)?|gettimeofday|time|clock|mach_absolute_time)"')),
}


def code_of(text):
    """The file's code: docstrings and comments blanked, the line numbers kept."""
    text = re.sub(r'"""(.|\n)*?"""', lambda m: "\n" * m[0].count("\n"), text)
    return re.sub(r"#[^\n]*", "", text)


def read(path):
    """[(rule, the first line that reads it)] of one file."""
    code = code_of(path.read_text(encoding="utf-8"))
    found = []
    for rule, (_listed, pattern) in RULES.items():
        m = pattern.search(code)
        if m:
            found.append((rule, code.count("\n", 0, m.start()) + 1))
    return str(path.relative_to(ROOT / "src")), found


def problems(files):
    """The unlisted readers of `files` ([(path, [(rule, line)])]), then the stale listed ones."""
    reads = {rule: set() for rule in RULES}
    for name, found in files:
        for rule, line in found:
            reads[rule].add(name)
            if name not in RULES[rule][0]:
                yield "src/%s:%d %s" % (name, line, rule)
    for rule, (listed, _pattern) in RULES.items():
        for name in sorted(set(listed) - reads[rule]):
            yield "stale %s line: %s" % (rule, name)


def main():
    paths = [p for p in sorted((ROOT / "src").rglob("*.mojo"))
             if not APART & set(p.relative_to(ROOT / "src").parts)]
    with concurrent.futures.ProcessPoolExecutor(os.cpu_count()) as pool:
        files = list(pool.map(read, paths, chunksize=32))
    bad = 0
    for line in problems(files):
        bad += 1
        print("ENTROPY FAIL %s" % line)
    print("check_entropy_readers: %d files, %d problems" % (len(files), bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
