# Asks for Modular

Features we wait for instead of working around (CLAUDE.md, "Wait for Mojo and Modular"). One section per ask:
what we need, where it would be used, what we do meanwhile.

## Mojo 1.2.0 / MAX 26.7.0 recheck (2026-11-11)

The owner approved upgrading from Mojo 1.0.0 / MAX 26.5.0. The local recheck
used Mojo 1.2.0 (`2016d0cd`) / MAX 26.7.0. Complete sources, compiler output,
controls and runtime failures are retained in
`~/mojolearn-evidence/modular-check-20261111/`; `SUMMARY.md` and `results.tsv`
distinguish the minimal probes from full product and fixture qualification.
The upgrade integration and compilation remain owned by the orchestrator.

- **IPCA nested immutable List capture: fixed upstream.** The original
  `13_immutable_nested_capture` and flat/no-closure controls compile with exit
  zero. The prior compiler crash (139) remains preserved. The temporary,
  owner-authorized six-field test-room layout is removed: the original nested
  storage is restored with all CPU15/GPU17 cases and oracles intact. Full
  restored-fixture compilation and execution remain pending; a minimal
  compile is not a numerical runtime result. No issue was filed.
- **DBSCAN mutable field capture: fixed upstream.**
  `01_mutable_field_capture` and both controls now compile with exit zero.
  The existing scoped mutable borrow in `dbscan_state_suite.mojo` retains
  all 33 parallel writes, the owner move and allocation-identity assertions.
  The formerly blocked 28 fixtures still await full compilation/execution.
  No issue was filed; old diagnostics and reproduction sources remain.
- **DeadArgumentElimination `surveyUse`: fixed upstream.**
  `tools/dbscan/compiler_repro_dead_arg_elim.mojo` compiles on the new
  toolchain; the old abort (134) remains preserved. Existing
  [Modular issue #7164](https://github.com/modular/modular/issues/7164) was
  closed as completed on 2026-10-14. This does not establish DBSCAN runtime
  correctness by itself.
- **OPTICS capture: our ownership error, not an open compiler bug.**
  Mojo 1.2 diagnoses competing captured container/interior origins. The
  fixture now captures one outer result-storage pointer and derives its
  nested read-only field pointers within the callback. It retains the owner,
  parallel row checks, nine CPU/GPU cases and every numerical assertion;
  no copy, cast or serial replacement is introduced. Compilation/execution
  of the correction remain pending. The original diagnostic/control remain.
- **Runtime PythonObject defaults: still open, filed as
  [Modular issue #7543](https://github.com/modular/modular/issues/7543).**
  `PythonObject(None)` used as a runtime argument default is evaluated at
  compile time and fails on both versions; explicitly passing it compiles.
  The 18-line reproduction, control and filed ask are retained under `src/`
  and `issues/default_arg.md`. Keep explicit runtime arguments; no Python
  fallback or compiler patch is authorized.
- **Loop-carried PythonObject read then reassigned: new in 1.2.0, filed as
  [Modular issue #7546](https://github.com/modular/modular/issues/7546).**
  A `PythonObject` local read and then reassigned in the same loop iteration
  fails lowering with `_cpython.mojo:2208:24: error: operand #1 does not
  dominate this use` (the destructor's `kgen.call_indirect` uses the loop's
  block argument). Mojo 1.0.0 compiles and runs the same 14-line file. It
  blocked seven host units (byte_trainer, orchestration, classical_trees,
  classical_family, tokenizer, classical_prep, classical_decomp) at eight
  loops, every one a `PythonObject(None)` "not read yet" sentinel. Those
  sentinels are now typed `Optional[PythonObject]` (same reads, same order),
  which lowers on 1.2.0. Reproducer, control, bisection steps and the filed
  text: `~/mojolearn-evidence/mojo12-dominate/` (`dominate_min.mojo`,
  `dominate_control.mojo`, `ISSUE.md`). No lowering-flag change, toolchain
  patch or Python fallback. Once #7546 is fixed the Optional form stays: it is
  the typed form of an absent value, not a workaround.
- **Concurrent shared DeviceContext submission on Metal: still open, filed
  as [Modular issue #7544](https://github.com/modular/modular/issues/7544).**
  The retained recheck failed in two of three runs on each version. Selecting
  streams still failed in four of six runs; the Apple context reported one
  stream. Sources and complete failures are in `src/`, `out/` and
  `issues/metal.md`. Ordered GPU numerical suites make no shared-context
  concurrency claim. No fallback, unsupported runtime patch or unchanged
  rerun is introduced by this fixture update.

The mutual-recursion/default deadlock and missing-kernelId cases were not
reproduced with a new minimal case. The older AMD/NVIDIA/Linux asks below
were not rechecked on those platforms and retain their existing status.

## Masked (subset) warp reduction and native grouping on AMD (2026-10-07, lane trees-hist-ideas)

**Need.** Warp-aggregated histogram atomics in their general form: lanes that hit the same histogram cell
(`std.gpu.primitives.warp.match_any`) add their values once. That needs a reduction over an ARBITRARY lane
subset, the group mask `match_any` returns:

- NVIDIA: `redux.sync.add.s32 dst, src, membermask` (sm_80+), or `__reduce_add_sync(mask, v)`. Mojo's `warp`
  module exposes `sum`/`reduce` over the whole warp or a lane group of fixed width, not over a member mask.
- AMD (CDNA, wave64): no hardware match or masked reduce. `match_any` builds for gfx942 (probed 2026-10-07),
  but we do not know whether it lowers to a per-distinct-value loop; its cost on a 256-bin key is the question.
  A documented cost model, or a native lowering, would let us decide.

**Where.** `src/gbdt/methods/greedy_subsets_searcher/kernel/hist_2_one_byte_8bit.mojo` (`h8_add_point_wave`), and the
same pattern in RF class-count histograms and categorical/CTR counters (low-cardinality bins).

**Meanwhile.** One atomic per lane. The whole-wave-only aggregation we tried (`MOJOLEARN_TREES_HIST_WARP_AGG`:
`warp.broadcast` + `vote` + `warp.sum` when every lane hits the same cell) was timed as noise / loser on the L40S
and deleted on 2026-11-24 (docs/TOMBSTONES.md). No hand-written intrinsic or inline assembly.

## DeviceContext memory manager reserves 90% of free VRAM per process on AMD (2026-10-16, amd-investigate)

**What we see.** On an AMD Instinct MI300X VF (ROCm 7.2.4, gfx942), the first non-small allocation of a process makes MAX's
DeviceContext memory manager take one chunk of 90% of FREE VRAM (`hipMalloc` of 184.9 GB, about 4.2 s) plus 1.28 GiB of
pinned host memory. A following process waits about 5 s for that chunk to be released and cleared (ttm delayed delete and
SDMA clear), and a second concurrent process on the same GPU starves: allocations fail, later HIP calls return
`hipErrorUnknown`/`hipErrorNoBinaryForGpu`, and `libamdhip64.so.7.2.70204` segfaults in its allocation-failure path
(`segfault at 8 ... lock xadd`).

**The ask.** A default that does not assume one process owns the GPU: a bounded or growing chunk (the binary already has
`growing_chunk_size_to` and `min_chunk_size`), or documented guidance for libraries that may share a device. Also, the
libamdhip64 null dereference on allocation failure belongs to AMD's CLR (reproducer: two concurrent processes with the
default manager on one VF).

**Where.** Every AMD process.

**Meanwhile.** The old Python package set `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE=1073741824` on AMD hosts with `setdefault`
(a caller's own setting wins), which MAX supports: fresh processes 0.78 s instead of 5.9 s, and concurrent processes run. NVIDIA keeps MAX's defaults. The C library and its adapters do not set it.

## Reproducible gfx942 code generation with a cold cache (2026-10-20, lane amd-compile-speed)

**Need.** `mojo build --target-accelerator gfx942` gives the same embedded AMDGPU code objects every time it compiles
the same source with the same flags. Measured at d181d9792 (Mojo cache wiped before every build): `build_mixture.sh`
3 distinct binaries in 5 builds at `-j 2`, 1 in 5 at `-j 1`; `build_tsa.sh` 2 in 4 at `-j 2`, 2 in 12 at `-j 1`. The
differences are inside kernels (gemm_identical, holtwinters): a few register numbers or two swapped instructions, so the
order of the compiler's own work changes its output, even with one worker. NVIDIA and CPU codegen of the same commits
matched in every cold pair (264 of 264 NVIDIA binaries).

**The ask.** Deterministic AMDGPU codegen (no pointer-ordered or thread-ordered iteration in scheduling or register
allocation), independent of `-j`, so two cold builds of one commit are byte-identical as on NVIDIA.

**Where.** `packaging/linux/build_sets.sh` (the gfx* sets' compiler workers, `AMD_COMPILE_JOBS_DEFAULT`),
`tools/release_reuse.py` (gfx rebuild NOTE), `tools/bincache.py` (the cache freezes the first bytes per key).

**Meanwhile.** The release contract is the output digest, checked on the hardware; the binding cache and release reuse
freeze shipped bytes. `tools/amd_compile_variance.sh` measures whether parallel workers change results or only bytes
and classifies each pair (`tools/compare_gpu_builds.py`: REORDERED and SAME-KERNELS are layout, CODE-DIFFERS is this
ask); the AMD worker count follows its verdict. We do not canonicalize or rewrite differing kernel code.

**2026-10-20 result.** The retained [MI325X experiment](../bench/results/amd_compile_variance/2026-10-20/summary.json)
at `6bf016f25eabf29f44e2cfed160d0d62151ce31a`, Mojo 1.0.0 (`ed45d567`), found
equal GMM results across two one-worker and three eight-worker cold builds.
The cross-worker binaries were REORDERED with the same 137 kernels. The
eight-worker default follows that result; this does not resolve the older
kernel-code variance above or establish results for other estimators.
The merged one-worker build also exited 139 after 515.196 seconds, while
eight workers completed in 794.290 seconds. Its crash log is retained with
the experiment; a minimized compiler-crash reproducer remains pending.
The empty merged canonical comparison (zero files on both sides) proves
neither numerical equality nor a compile-time speedup.

## PythonObject attribute assignment and calls retain one extra reference (2026-10-21, lane finish-leftovers)

**What we see.** In a Mojo Python extension built with the supported `std.python` API, four ordinary operations leave one
extra reference on the value after every intentional Python reference is dropped and garbage is collected, so the value is
never freed: direct attribute assignment `owner.value = value`, builtin calls `type(value)` and `list(value)`, and the
builtin method call `owner.append(value)`. The controls `no_op` and `return owner.value` balance (0 extra, collected).
Receiver counts are unchanged. A Python-only control passes all six cases. The source suggests two transfer sites:
`PythonObject.__setattr__` passes an owned value through `steal_data()` to `PyObject_SetAttrString` (which does not steal),
and `PythonObject.__call__` adds `Py_NewRef` around a transferred argument before `PyTuple_SetItem` (which does steal)
(`mojo/stdlib/std/python/object.mojo` at tag `mojo/v1.0.0`, lines 455-467 and 1270-1297).

**Reproducer.** `experiments/python_object_ownership/` (`_mojo_python_ownership.mojo`, `probe.py`, `README.md`,
`result-20261020.json`); imports only `std.python`, `std.python.bindings` and `abort`, never mojolearn.
`pixi run mojo build --emit shared-lib _mojo_python_ownership.mojo -o _mojo_python_ownership.so && python probe.py`:
build exit 0, probe exit 1 with the four failures. Retained source, binary, logs and hashes:
`~/mojolearn-evidence/core-completion-20261020/stdlib-ownership/`.

**Version.** Mojo 1.0.0 (`ed45d567`), macOS 26.5.2 arm64; reproduced under CPython 3.14.7 and 3.12 with the same binary.

**Impact.** Every native owner that stores Python objects on a Python instance or passes them to Python calls leaks them.
`python/mojolearn/tests/test_model_native_lifetime.py` fails for the llama, mamba and mamba2 `CausalLM` families (the caller's
owner and layer list each keep one extra reference after the state is deleted). Object lifetime is one of the conditions
that kept the native LinearRegression/Ridge owner inactive until 2026-10-21 (see below).

**The ask.** A supported release in which `PythonObject` attribute assignment and ordinary calls (including builtin types
and methods) balance their owned references, with the six operation controls above, and the matching error paths, covered
upstream. The unchanged probe must exit 0, then the project lifetime tests must pass.

**Meanwhile.** We wait: no toolchain or standard-library patch, no compensating reference operations in product code, no
Python runtime substitute. Numerical and native-call audits stay valid for their boundaries but do not qualify lifetime.

**Designed around (2026-10-21, lane activate-linear-installer).** The native LinearRegression/Ridge owner (public since
then) never calls `PythonObject.__call__` with positional arguments, `__setattr__`, `__setitem__` or a set literal on its
hot path. `bindings/py_balanced.mojo` calls the documented CPython entries directly with their documented ownership
(`PyObject_Call` on a tuple it owns and releases once, `PyObject_SetItem`, `PyObject_SetAttrString`, `PyObject_Type`,
`PySequence_Contains`; arguments borrowed, results owned). Nothing adds or drops a reference to offset the standard
library. `python/mojolearn/tests/test_native_classical_public.py` checks that the caller's arrays keep their reference
counts, the model and its outputs are collected, and repeated calls allocate nothing lasting. The ask stands: once the
supported operations balance, these call sites can return to the ordinary syntax.

**Shared shells (2026-10-21, lane leak-shared-helpers).** The shared door helpers (`bindings/generation_buffers.mojo`,
`native_json`, `native_transport`, `native_codec`), the SmallMLPTrainer, Sequential, CausalLM, Samba, parallel,
cross-vendor and autograd doors, and every host binding's `operator.index` argument read use the same helpers.
`python/mojolearn/tests/test_native_steady_state.py` holds the caller's input reference counts and the traced bytes per
call flat for `SmallMLPTrainer.train_step`, the byte-LM `train_step`, `Sequential.fit`, `CausalLM.generate` and both
`sha256_hex` doors. Measured on the Mac (Mojo 1.0.0, CPython 3.14), quietest of four 200-call windows after 500 warm-up
calls: SmallMLPTrainer 10.4 KB to 39 B per call, Sequential.fit 3.2 KB to 17 B, CausalLM.generate 59.4 KB and two
references on the caller's ids to 8 B and none, the byte-LM `sha256_hex` one reference on the caller's bytes to none (the
byte-LM `train_step` was already flat). `python/mojolearn/tests/test_model_native_lifetime.py` passes for all three
families. Retaining every array had also hidden reads after a local's last use (Mojo destroys a local at its last named
use): the decode loop read `logits` by address after that point, which showed as nondeterministic sampled tokens once
arrays were freed. Every array read by raw address now stays alive until the reading call returns. the retired layer-placed causal LM class's
remote layer states, now freed, release their worker state through a native lifetime owner instead of a Python
`__del__`, which would have run inside the native calls that drop them.

## PythonObject slices release borrowed None defaults (2026-10-22)

**What we see.** Mojo 1.0.0 (`ed45d567`) converts an omitted slice bound or step
using borrowed `Py_None()`, passes it to `PySlice_New` (which borrows its inputs),
then decrements it as if it owned the reference. Each omitted component loses one
`None` reference. The pinned source is
[`python_object.mojo` at `mojo/v1.0.0`, `_slice_to_py_object_ptr`](https://github.com/modular/modular/blob/mojo/v1.0.0/mojo/stdlib/std/python/python_object.mojo#L1736-L1765).
The public [CPython slice API](https://docs.python.org/3/c-api/slice.html#c.PySlice_New)
accepts null defaults, returns a new slice reference and does not steal the bounds.

**Reproducer and impact.** On CPython 3.11, 200 `PythonObject("abcdef")[0:2]`
operations lose exactly 200 `None` references. Two controls balance: 200 calls to
`PySlice_New(start, stop, null)` plus `PyObject_GetItem`, and 200 owned
`PythonObject(None)` constructions. The pinned-toolchain standalone probe exits
0 and retains its source, log and interpreter provenance under
`~/mojolearn-evidence/takeover-0856-20261021/none-refcount-3b5991a57/`
(`slice_probe.mojo`, `slice-probe-pixi.log`). A first invocation without the pixi
stdlib environment failed and is retained separately. Successful public model
loads lost about 139 references each on three frozen binaries, including the
previously accepted `b9f12538c`. The combined `3b5991a57` NumPy 1.26 suite passed
323 assertions but aborted at interpreter shutdown while deallocating `None`;
that run is a failure, not a passing qualification. CPython's immortal-None
versions can hide this defect from a refcount-only test.

**The ask.** Balance all explicit and omitted start/stop/step combinations in a
supported release, including negative/zero steps, failed item access, repeated
calls and interpreter shutdown on supported non-immortal-None Python versions.
We do not modify the toolchain or adjust references to offset the defect.
`bindings/py_slice_native.mojo` instead uses the documented slice/item APIs with
owned bound, slice and result objects, as confirmed by the control above. It is
only ownership machinery; product callers must still admit native receivers and
bounds before calling it. The public repeated archive-load regression covers
successful consumed state and late schema errors in fresh interpreters. This
source repair is pending native build and execution at this checkpoint; the
original shutdown failure and unaffected accepted evidence remain retained.

## sm_120 AOT miscompiles a SIMD lane written under a per-lane guard (2026-10-23)

**What we see.** Binaries built with `--target-accelerator sm_120` (RunPod RTX 5090, driver 580.178.04) return wrong
values for one lane of a SIMD local whose lanes are each written under their own `if` inside a `comptime for`. The same
source is right on sm_89, gfx942, Apple and under JIT on the same GPU (first seen 2026-09-14 in `src/core/gram_splitk.mojo`).
On 2026-10-23 it changed the tree structure of every Ordered-boosting GBDT fit (5 identity lanes: 8-leaf trees where every
other column grows 64) while the PTX fused-op census for sm_89 vs sm_120 was identical, which points past the PTX at the
sm_120 back end.

**The ask.** Fix lane-masked insert/extract of SIMD values held in registers on sm_120 (or the ptxas path it reaches), and
add a regression test for a guarded per-lane write in an unrolled loop. Until then our kernels keep such scratch in
`InlineArray` or write every lane unconditionally from a selected value (lane/sm120-tree-identity 45b2db146); no compiler
output is patched.

## Runtime worker-thread count: a supported knob, and honoring the cgroup CPU quota (2026-10-24, fix-round2-host)

**What we see.** Every Mojo process starts one runtime worker per logical CPU it sees: 128-144 threads on the RunPod
L4 pod (nproc 128), whose cgroup grants only 13.6 CPUs (`cpu.max` "1360000 100000"). One process alone is fine (a
4-tree forest fit in about 10 s), but a parallel driver's parent plus its worker process, each with ~144 runtime
threads, slowed the first pooled shard to 47 s and never finished the second within 90 s
(`tools/repro_par_forest.py`, `verify --lanes par-forest`). The AMD MI325X box (no quota) is unaffected.

**Need.** (1) A documented way to set the runtime's worker count per process (an environment variable or an API
called before the first parallel launch), and (2) a default that respects the process's affinity mask AND its cgroup
CPU quota (cgroup v2 `cpu.max`, v1 `cpu.cfs_quota_us`/`cpu.cfs_period_us`), as Go, the JVM and .NET do. The runtime
libraries contain an undocumented `MODULAR_THREAD_BUSY_WAIT_US` (worker busy-wait before sleeping) and a
`runtime.worker_stack_size_mb` key, but no documented worker-count setting
(https://max.modular.com/environment-variables lists none), so we do not set either.

**Where.** `mojolearn._parallel_pool.DevicePool` (the parallel drivers: fit_forest and the other non-cooperative
drivers), the verifier's worker processes, and any user process that runs several mojolearn processes in one
container.

**Meanwhile.** The pool keeps one worker per device, created once and reused for every request; the parent blocks
in a pipe read (no spin) while workers fit; each worker's host loops get `MOJOLEARN_CPU_THREADS` = the effective CPU
budget (min of affinity, cgroup quota, an explicit MOJOLEARN_CPU_THREADS) divided by the worker count
(`_parallel_pool.effective_cpu_budget` / `worker_cpu_threads`). That bounds our own host splits; the Mojo runtime's
own worker count stays the runtime's until Modular ships the knob.

## Host shared-library bytes depend on the build machine's CPU despite an explicit `--target-cpu x86-64-v3` (2026-10-31, release-host-owner)

**What we see.** Release 0.8.63 (source 6b2e4bc320, mojo-1.0.0 / max-core-26.5.0, the same pixi lock and the same
container image on every leg) compiles each merged CPU host shared library with `mojo build --target-cpu x86-64-v3`
(that release's merged-group build script, deleted since with the old package) on three GitHub
ubuntu-24.04 runners. The recorded inputs (source closure digest, compiler bytes, flags, environment except a
CUDA-only staging variable no host command reads) are identical on all three. Four of the five host libraries come
out byte-identical. `_mojolearn_native_neural_host.so` does not: the runners on AMD EPYC 9V45 and EPYC 9V74 produce
848fbdb544dd..., the runner on AMD EPYC 7763 produces b02d72c83e8e... The files are the same size and have the same
strings. 27,354 bytes differ. The bytes follow the machine that compiled them, not the requested target.

**Need.** For an explicit `--target-cpu`, the host code (and any cost model, tuning or feature detection behind it)
should depend only on the requested target and the inputs, never on the build machine's CPU (its `cpuid`,
microarchitecture or core count). If some pass reads host properties, document it and add a flag to turn it off.
Byte-reproducible builds across machines are how we prove a release's host bindings are the same as the ones we
tested.

**Where.** Every Linux release build: the host bindings ship once in `mojolearn-core`, and the release proves that
every build leg produced them.

**Cause found on our side (2026-11-13, lane bincache-define-host-leg).** `mojo build --help` says
`--target-features` "Defaults to the host features", independently of `--target-cpu`. Our scripts pinned only the
CPU, so the build machine's features reached the compile. Every Linux x86-64 pin now passes
`--target-features` with the x86-64-v3 list (`tools/ops/capi_build.sh`). This ask is withdrawn once one candidate
shows equal host bytes from runners with different CPUs; then the composition below is deleted.

**Meanwhile.** The C library is built once per column on one machine (`tools/ops/capi_release_build_job.sh`), so the
release ships one set of host bytes; the old release's host-composition step went with the old package. Evidence:
`~/mojolearn-evidence/release/0.8.63/6b2e4bc3208d/legs/<leg>/GHA/shards/6/box.txt` (runner CPU) and
`.../release-build/build/compile-inputs.json` (recorded inputs).

## Linux x86-64 host build drops a floating-point compare that selects the k-means++ seeding (2026-10-31, cpu-identity-0863)

**What we see.** `src/cluster/host/kmeans_oracle.mojo::host_fit_main` chose its seeding with
`elif init == INIT_KMEANS_PLUS_PLUS and oversampling_factor != 0.0: host_init_scalable(...) else: host_kmeans_plus_plus(...)`.
In the Linux x86-64 builds of the merged CPU host library `_mojolearn_native_forest_host.so` (mojo-1.0.0 /
max-core-26.5.0, `--target-cpu x86-64-v3`, release 0.8.63 on the GitHub runners and the same source rebuilt on a RunPod
AMD EPYC 7K62 pod), the compiled `host_fit_main[with_init=true]` never compares `oversampling_factor`: the disassembly
dispatches `init == 2` to the array start, `init == 1` to `host_init_random`, `init == 0` straight into the inlined
scalable seeding (it calls `host_sum_device`), and calls `host_kmeans_plus_plus` only for other init values. The factor
argument is read only by the scalable arm's multiply. The caller (`gmmh_fit`, `GaussianMixture`'s classic start)
passes 0.0 in `xmm1`. So on the Linux CPU column every GaussianMixture fit seeded through k-means|| while macOS and the
NVIDIA, AMD and Apple GPUs seeded classically: the identity card's first divergence is `init.centroids`
(Linux `2eb98b22b304b606`, which an Apple M4 reproduces by running the scalable arm at factor 0.0; every other column
`53da4f39b33e0fd6`). A trace line printed inside `host_fit_main` just before the branch read `init=0 oversampling=0.0`,
and the classic function's own trace lines never appeared. The same source and flags cross-compiled for
`x86_64-unknown-linux-gnu` on macOS (the merged group root, and a standalone object) keep the compare
(`vucomisd` / `setp` / `setne` feeding the branch).

**Need.** A floating-point comparison of a runtime argument must not be removed, and the result must not depend on the
machine that runs the compiler. If a pass proves facts about the argument across the module, we would like to know
which, since the module has a caller that passes 0.0.

**Where.** Every Linux CPU host build; any host code whose control flow depends on a float argument could be exposed.

**Meanwhile.** `host_fit_main` stores the factor in a volatile stack slot, reloads it, and decides from the magnitude
bits (the same answer as IEEE `!=` for every input). The pod build of that spelling matches the NVIDIA record on all
180 gmm and gmm-sample parts. Evidence: `~/mojolearn-evidence/rel0863/pptrace/` (`gmm_card_linux3.tsv`,
`pp_gmm4.json`) and `~/mojolearn-evidence/rel0863/gmm-trace/gmm_trace_linux_cpu.tsv`.

## Compile time and memory of one `mojo build` grow far faster than its source closure; nothing is reused across builds (2026-11-04, small-compiles-everywhere)

**Need.** Either a supported unit of separate compilation that a later `mojo build` can reuse (a
precompiled package of shared, already-instantiated modules whose bytes are a pure function of
their sources and flags), or a deterministic, content-addressed compile cache inside `mojo build`.
And a per-module compile profile (time and peak memory per imported module, like
`-ftime-trace`), so we can see which module of a group dominates.

**Measured (no compile was run for this entry; the numbers are the retained 0.8.65 release
records).** One merged compile per group on a 16 GiB GitHub runner, closure = distinct Mojo files
the group imports (docs/build/COMPILE_CLOSURES.md):

| group (Linux, host set, CPU column) | closure files | seconds sm_89 / sm_80 / gfx942 leg | recorded peak |
|---|---:|---|---|
| `_mojolearn_native_forest_host` (15 members) | 440 | 200 / 107 / 143 | 11 GiB |
| `_mojolearn_native_neural_host` (9 members) | 421 | 547 / 415 / 459 | 10 GiB |
| `_mojolearn_native_x_host` (9 members) | 555 | 369 / 454 / 463 | 10-11 GiB |
| `_mojolearn_native_host` (7 members) | 702 | 1563 / 1164 / 1655 | 13-14 GiB |
| `_mojolearn_native_tokenizer_host` (6 members) | 739 | 1530 / 1205 / 2107 | 14 GiB (stopped at 15 GiB on 2026-11-02) |

The two slowest host groups read 1.3-1.7x the files of the fastest but take 6-15x as long and sit
next to the runner's memory limit; a single whole-set host compile passed 40 GB in 0.8.59. Forty
files (`src/core/device_plan.mojo`, the experiment guards, the shared kernels) are in every one of the
9 Linux groups and are recompiled, and their generics re-instantiated, by each of the 9 compiles
of every leg, because no compiled form of a module survives one `mojo build`.

**Where.** Every release leg (9 groups x 3 Linux legs, 13 groups on the Mac), every
`tools/box_merged_verify.sh` identity job, every development build.

**Meanwhile.** Standard optimized builds only (no -O0, no hand-split modules). We cache whole
group binaries by exact source closure (tools/bincache.py, key rule closure-v2), so a change
recompiles only the groups whose closure it reaches, and we propose smaller groups by closure
overlap (docs/build/COMPILE_CLOSURES.md). Neither removes the per-group cost of the shared files.

## Mojo 1.2 no longer unrolls or if-converts a trip-count-4 loop branching on its induction variable (NVPTX) (2026-11-16, sqrt-comptime-step)

**What we see.** `portable_sqrtf` (`src/checks/numerics.mojo`, source unchanged since 0.8.55) ends in a four-candidate
correction, `for k in range(4): if k == 0: cb = yb - 1 elif k == 1: ... else: cb = yb + 2`, then a residual compare.
Mojo 1.0.0 fully unrolled it and lowered the chain to `selp` (1,604 sites in 395 kernels of 0.8.55). Mojo 1.2.0 (2016d0cd)
emits a rotated loop with `setp`/`bra` chains (0 `selp`, 1,054 branch-form sites). In
`pinned_distance_register_tile_kernel` (32 inlined square roots per thread) registers went 81 -> 119 and warps per SM on
sm_89 at 128 threads per block 20 -> 16 (SASS: ISETP +262, IMAD +172, BRA +96, FSEL -64); kNN, HDBSCAN and KDE rows on
the NVIDIA L40S are 1.31-1.58x slower than 0.8.55. Evidence: `~/mojolearn-evidence/kernel-attribution-20261116/`
(ATTRIBUTION.md, the `fam_55_67/knn` PTX and SASS diffs).

**Smallest reproducer.**

```mojo
def pick(x: Float32, y: Float32) -> Float32:
    var yb = rebind[UInt32](y.to_bits())
    var best = y
    var rb = abs(fma(-y, y, x))
    for k in range(4):
        var cb: UInt32
        if k == 0:
            cb = yb - 1
        elif k == 1:
            cb = yb + 1
        elif k == 2:
            cb = yb - 2
        else:
            cb = yb + 2
        var c = bitcast[DType.float32](cb)
        var r = abs(fma(-c, c, x))
        if r < rb:
            best = c
            rb = r
    return best
# Kernel: out[i] = pick(x[i], y[i]) inlined 32 times per thread; build for sm_89 with Mojo 1.0.0 and 1.2.0 and
# compare `selp` counts in the PTX and registers per thread in the cubin.
```

**The ask.** Restore the 1.0 lowering (full unroll plus if-conversion to selects) for a constant-trip-count loop whose
body branches on the induction variable, or say which pass or option changed (LLVM unroll, SimplifyCFG or
SpeculativeExecution thresholds for NVPTX) and how to request the old behaviour.

**Meanwhile.** An ordinary source form, not a patch of compiler output: the step is written as `comptime for k in range(4)`
with a compile-time offset, the same operations in the same order (bits unchanged). It is the default since 2026-11-18
(NVIDIA L40S A/B ab2: digests equal on 36 cells, hdbscan taxi 0.80, knn taxi 0.84; docs/apple-fast/EXPERIMENTS.md);
The run-time loop was deleted 2026-11-23 (lane/ab-prep-neural; code at 4d76a9e16e). The ask stands: the loop form is the
natural one and Mojo 1.0 compiled it to selects. Nothing has been sent to Modular.

## A raw `METH_FASTCALL | METH_KEYWORDS` method on a bound type (2026-11-17, fb2-lr)

**What.** `PythonTypeBuilder.def_py_c_method` (Mojo 1.2, std/python/bindings.mojo) accepts `PyCFunction`
(`METH_VARARGS`), `PyCFunctionWithKeywords` (`METH_VARARGS | METH_KEYWORDS`) and `PyCFunctionFast` (`METH_FASTCALL`).
There is no form for `PyCFunctionFastWithKeywords` (`METH_FASTCALL | METH_KEYWORDS`, signature
`(self, PyObject *const *args, Py_ssize_t nargs, PyObject *kwnames)`); the source says "is not implemented here yet".

**Why it matters.** A public per-step scalar method (`schedule.lr_at(t)`, called once per optimizer step, 100,000
times in a board row) must accept `t=` by keyword, as the Python method it replaced did. The only keyword-accepting
raw form makes CPython pack a one-item tuple on every positional call; `METH_FASTCALL` would pass the argument in
place and pay for keywords only when `kwnames` is non-null.

**Smallest reproducer.**
```mojo
from std.python import PythonObject
from std.python._cpython import PyObjectPtr, Py_ssize_t
from std.python.bindings import PythonModuleBuilder

struct Box(Movable, Writable):
    var x: Int
    def __init__(out self): self.x = 0

def get_c(py_self: PyObjectPtr, args: Pointer[PyObjectPtr, MutUntrackedOrigin],
          nargs: Py_ssize_t, kwnames: PyObjectPtr) abi("C") -> PyObjectPtr:
    return py_self

# m.add_type[Box]("Box").def_py_c_method(get_c, "get")   # no overload accepts this signature
```

**The ask.** A `def_py_c_method` (and `def_py_c_function`) overload taking `PyCFunctionFastWithKeywords`, registered
with `METH_FASTCALL | METH_KEYWORDS`; ideally also have `def_method` with keyword support use it.

**Meanwhile.** `lr_at` / `bits_at` use the supported `METH_VARARGS | METH_KEYWORDS` form
(bindings/lr_schedule_block_door.mojo): one CPython tuple per call, no other per-call work of ours. Sent to Modular
on 2026-11-17 with Andrew's word: https://github.com/modular/modular/issues/7640 (checked first: not in 1.2.0 or
upstream main, no existing issue; #6521 names it as not yet done).

## `cuStreamIsCapturing` on every enqueue, and host cost per `enqueue_function` (2026-11-18, fb15-sync-counts; NOT SENT)

**What.** nsys on an L40S (driver 595.112.07, MAX 26.7 / Mojo 1.2, wheel d652a4b0a1) counts about two
`cuStreamIsCapturing` calls per enqueued operation (copy, launch, memset, event record) and per
`DeviceContext.synchronize`: global-avgpool infer 6 per call (1 H2D + 1 launch + 1 sync), batchnorm2d 18, layernorm
47, select-d fit 81, label-encoder fit 71, isotonic predict 60, adagrad fit 109. Each takes 1-2 us of API time
(select-d 0.014 ms x 81 = 1.1 ms per fit, label-encoder 0.74 ms per fit, adagrad 2.0 ms per fit). None of these calls
is ours: no Mojolearn source calls or wraps it; it is inside the runtime's enqueue path (`libAsyncRTMojoBindings`,
`libKGENCompilerRTShared`).

**Ask.** Query the capture state once per stream (or when a capture begins or ends through the runtime), not on every
enqueue; a stream this process never captures cannot change state between enqueues.

**Second ask, same path.** Small entries spend 50-80 us per launch on the host outside the CUDA API (select-d fit:
1.38 ms for 19 launches; global-avgpool infer: 84 us for 1 launch). Please document the per-call cost of
`ctx.enqueue_function[kernel](...)` (function lookup or compile cache, argument packing) and whether a function
compiled once (`ctx.compile_function[kernel]()`) and enqueued with its handle skips that work; and whether dropping a
`DeviceBuffer` frees it in stream order (so a free after enqueued work needs no `synchronize`).

**The last question is answered (read 2026-12-22): no.** Modular's stable documentation, "Keep a buffer alive until the
work finishes" (https://max.modular.com/gpu/memory-management/): "Some backends free a buffer's memory as soon as Mojo
destroys it, even if queued work still uses it." It does not name the backends. A buffer is named after the
`synchronize()` that follows its last queued use (`tools/pointer_lifetime_lint.py`, rules `queued-buffer`
and `release-no-wait`).

## Supply or pin the host math library the runtime links (2026-12-09, host-math; NOT SENT)

**What.** The Mojo runtime libraries a Mojo shared library loads and ships (libKGENCompilerRTShared,
libAsyncRTRuntimeGlobals, libAsyncRTMojoBindings, ...) import C99 math from the machine's libm (`log10` when the
runtime formats a float; `sqrt` since MAX 26.7). libm's transcendental functions differ in the last bit between glibc
versions, musl and Apple's libSystem, so host bits of a library built with Mojo can depend on the user's machine.

**Ask.** A way to supply or pin the host math library the runtime links (a build option naming the library, or runtime
libraries that call no platform libm), so a library built with Mojo gives the same host bits on every machine.

**Meanwhile.** The build renames those imports to an owned library shipped beside the runtime (stage OWNED HOST MATH,
switch `MOJOLEARN_HOST_MATH_OWNED`; tools/ops/host_math.py, docs/build/HOST_MATH.md), an authorized exception to
"do not rewrite toolchain output", deleted when this ships.

## `linalg.matmul` over bfloat16 operands does not build for gfx942 (2026-12-16, release build; NOT SENT)

**What.** With MAX 26.7.0 / Mojo 1.2.0, `matmul[transpose_b=..., target="gpu"](c, a, b, ctx)` with float32 `c` and
bfloat16 `a`, `b`, built with `--target-accelerator gfx942`, aborts the compiler:
`LLVM ERROR: Cannot select: intrinsic %llvm.amdgcn.fdot2.f32.bf16`, in pass "AMDGPU DAG->DAG Pattern Instruction
Selection" on `gemv_split_k_float32_bfloat16_bfloat16_64_...`. The same call with float16 operands builds for gfx942,
and the bfloat16 call builds for sm_80 and sm_89. The dot instruction the gemv path emits is not one gfx942 has.

**Ask.** Select the bfloat16 dot only on targets that have it, and give gfx942 the path float16 takes (or the
float32-accumulating product without that instruction).

**Meanwhile.** `autocast='bfloat16'` on the AMD column runs the float32-word path (`src/autograd/amp_half.mojo`
`AMP_HALF_BF16`): the same rounded values, without the half-precision kernels' speed and memory; float16 keeps them.
Removed when the kernel builds there.

## Apple's shader compiler does not finish a kernel that picks a loss formula by a run-time kind (2026-12-16, local note; NOT SENT)

**What.** Mojo 1.2.0 / MAX 26.7.0 on an Apple M-series GPU (macOS 26.5.2, `AGXMetalG16G_B0`). A kernel whose body is
`d[t] = loss_term(Int(kind), p[t], y[t], 1.0)` (src/autograd/loss_ops.mojo of before, a chain of `if kind == K`
over 14 float formulas: squared, absolute, Huber, the stable BCE-with-logits, smooth L1, NLL, KL, BCE, four Poisson
forms, soft margin, hinge), launched with a run-time `kind`, never returns from the first launch: the process sits
at 100 % CPU in `AGXG16GFamilyDevice newComputePipelineStateWithDescriptor` ->
`UserCommonShaderFactory::createComputeProgramVariant` (a `sample` of nn_losses3 at OP=1200: 1761 of 1761 samples
there, more than ten minutes). The same body with the kind as a compile-time parameter, one kernel per kind, builds
in 30 to 80 ms for every kind 1..17; `loss_term_dp` with a run-time kind builds. Reproducer (32 threads, 24 words):
`~/mojolearn-evidence/metal-20261216/lossbis.mojo` (`lossbis K` for a fixed kind, `lossbis 100` the run-time kind
that hangs, `lossbis 101` the run-time `loss_term_dp` that builds), driver `runbis.sh`, the sample `hang.txt`.

**Ask.** Bound or fix the Metal pipeline compiler's work on such a kernel (or report the failure), so a launch
either builds or raises.

**Meanwhile.** Every elementwise loss kind is its own kernel (autograd/loss_ops.mojo OP_LS_KIND_FWD / _DP / _DY +
kind, autograd/fold_ops.mojo OP_AGS_LOSS_PART / _DP / _DY + kind), chosen once per launch on the host
(autograd/loss_launch.mojo), on every column, with the words of before. checks/native_tests/loss_kind_kernels.mojo
launches every kind in every form on the device. This form is kept even when the compiler is fixed: a kernel per
kind does no per-element switch.

## A struct stored whole into device memory crashes Apple's metallib link (found 2026-12-16; local note, not sent)

`leaf_kernel` with `cover=True` (ensemble/decisiontree/batched_levelalgo/kernels/builder_kernels_impl.mojo) stored a
two-`Int` struct into a slot of a global-memory array, after a loop that reads threadgroup memory. `mojo build` for
Metal ends in "Metal Compiler failed to compile metallib ... air-lld command failed due to signal" (segmentation
fault 11), every time; storing only the one changed field builds and runs. Mojo reports no source location.
