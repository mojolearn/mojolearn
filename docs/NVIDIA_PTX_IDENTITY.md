# NVIDIA PTX: a normal target

Andrew 2026-10-10: PTX is a normal target; no flag.

## Distribution layout

The release packages native `sm_89` and PTX `sm_80` in one wheel,
`mojolearn-nvidia` (Andrew 2026-11-05), at the existing loader paths
(`cuda_native/sm_89`, `cuda_ptx/sm_80`). Its marker binds the PTX manifest's
SHA256.

Releases through 0.8.52 shipped native `sm_89` only. The native and PTX
sets together packed at 134.1 MiB, over PyPI's 100 MiB file limit, so
releases 0.8.53 to 0.8.65 shipped the PTX set in its own exactly pinned
`mojolearn-nvidia-ptx`. PyPI granted `mojolearn-nvidia` 250 MiB per file on
2026-11-04 (`packaging/pypi_limits.json`) and the two sets pack to about
63 MiB, so the split is undone.

Upgrading from a release with `mojolearn-nvidia-ptx`: pip installs the new
`mojolearn-nvidia`, which writes the `cuda_ptx/sm_80` files over the old
ones, and leaves `mojolearn-nvidia-ptx` installed because nothing removes
an orphaned distribution. The loader never reads it; a stale PTX file the
new manifest does not list fails the manifest check at import (fail
closed), never loads. A later `pip uninstall mojolearn-nvidia-ptx` deletes
the files its old RECORD lists, which are now `mojolearn-nvidia`'s, and the
import then refuses with "missing its PTX set"; the repair is
`pip install --force-reinstall --no-deps "mojolearn-nvidia==<version>"`.

## Available build slots

The NVIDIA install supports two kinds of set, registered in
`python/mojolearn/gpu_plugins.py`:

| Slot | Directory | Code | Runs on |
| --- | --- | --- | --- |
| native `sm_89` | `cuda_native/sm_89` | cubins (IDENTICAL compiled with a pinned ptxas, contraction off) | Ada (L40S, L40, RTX 4090, RTX 6000 Ada) |
| PTX `sm_80` | `cuda_ptx/sm_80` | rounding-pinned PTX, compiled by the driver on the user's machine | every NVIDIA GPU of compute capability 8.0 or newer |

Other native architectures stay registered (`sm_90`/`sm_90a`, Blackwell
`sm_100`/`sm_100a`, `sm_103`/`sm_103a`, `sm_120`/`sm_120a`, `sm_121`/`sm_121a`):
a wheel that carries one of those sets loads it. The release ships sm_89
because of PyPI's 100 MiB file limit (`pack_wheel.py` checks every wheel at
pack time and fails with the per-set sizes).

## What the loader does

`_backend._vendor_base`: native first, then PTX.

1. `MOJOLEARN_GPU_ARCH` picks a directory by name, as for any architecture;
   `MOJOLEARN_GPU_ARCH=sm_80` selects the PTX set.
2. A native set the device can run (exact match, the `a` suffix, or the
   same-family rule) is loaded.
3. Otherwise, **if the PTX set is installed**, on any NVIDIA device of compute capability 8.0 or newer (A100
   sm_80, A10/A40 sm_86, H100/H200 sm_90, Blackwell sm_100/sm_120, ...), the
   PTX set is loaded, in every numeric mode, IDENTICAL included. A device older
   than 8.0 refuses. Without a compatible native set or an installed PTX set,
   the GPU is unsupported by that install. The CPU is never substituted.

There is no flag, no admission record and no local qualification step. The
PTX set is checked like a native set before any binding loads: the vendor
marker (`gpu_plugin.json`) binds the PTX manifest (`PTX_BASELINE.json`,
schema `mojolearn.ptx-set.v2`) by SHA256, every binding must match the
manifest, and the manifest's source commit must be the clean installed
source. A missing or altered PTX set refuses at import.
`_backend.baseline_selection_receipt()` records the selection and every PTX
binding the process loaded.

## Identity: the PTX column

The PTX set's identity is decided the way every native set's is, by the
reference table (`python/mojolearn/verify_reference/table.json`):

- **Recorded once** on any NVIDIA box, `REPEATS=1`, through the PTX set:

  ```sh
  # in a built checkout of the frozen commit, with the cuda-sm_80 leg's
  # sets/cuda/sm_80 copied to python/mojolearn/cuda/sm_80
  tools/record_identity_column.sh nvidia-ptx-<gpu>-sm80 /abs/outdir
  ```

  The label `nvidia-ptx-*` makes the record the `ptx` device class; the
  script sets `MOJOLEARN_GPU_ARCH=sm_80` and its preflight refuses unless the
  PTX set is what loaded. `tools/identity_break.py` refuses a PTX run without
  a PTX label and a PTX label without the PTX set.
- **Admitted** with the other columns by `tools/admit_identity_columns.sh`.
  The PTX column never decides a reference: the reference is NVIDIA == AMD.
  Every PTX digest must equal it. A differing part is listed in the table's
  `ptx_divergent` and fails the admission (`PTX rc=1`).
- **IDENTICAL on PTX is allowed** when the PTX digests equal the NVIDIA ==
  AMD digests. A mismatch is a bug to fix in the PTX codegen, never a reason
  to rerun and never a reason for a separate qualification step.

## Where PTX codegen can differ from the native cubins

The native IDENTICAL sets are compiled here with a pinned ptxas (12.5) and
`--fmad=false`; the PTX set is compiled by the user's driver. These are the
places the two can produce different bits, and what holds each one:

1. **Contraction (FMA).** The driver JIT compiles with fmad on, so a plain
   `mul.f32` feeding a plain `add.f32` may become one `fma.rn.f32`.
   `packaging/linux/ptx_contract.py` gives every plain float `mul`/`add`/`sub`
   in the IDENTICAL set its `.rn` spelling (ptxas never contracts `.rn`
   instructions), and `ptx_baseline.py` refuses an IDENTICAL module that still
   carries one. A divergence here means an op the pass missed (an `f64` form,
   a vector form, a new mnemonic) or an explicit `fma` in the source that the
   native path reads differently.
2. **Flush to zero (ftz).** `.ftz` variants flush subnormal inputs and results
   to zero. The two paths must agree on every `.ftz` spelling; a driver default
   or a `-ftz` JIT option that differs from the cubin build flushes subnormals
   on one side only. Look for `.ftz` in the PTX and the denormal mode of the
   cubin build.
3. **Approximate math.** `rcp.approx`, `sqrt.approx`, `rsqrt.approx`,
   `ex2.approx`, `lg2.approx`, `sin.approx`, `cos.approx`, `tanh.approx` and
   `div.approx`/`div.full` are implementation-defined: their results can change
   between the ptxas that built the cubins and the user's driver, and between
   driver versions. `ptx_baseline.py` inventories every approximate instruction
   per module (`approx` in the manifest). IDENTICAL kernels must use the
   IEEE-rounded forms (`div.rn`, `sqrt.rn`, `rcp.rn`) or the owned math
   library; an approximate instruction in an IDENTICAL module is the first
   suspect for a divergent part.
4. **Target differences.** The PTX targets sm_80; the cubins target sm_89.
   Code paths keyed on the architecture at compile time (warp-level or
   tensor-core instructions, `__nanosleep`, async copies) can take a different
   branch, and a different fold order changes bits. IDENTICAL kernels must not
   key their arithmetic on the architecture.

## Build, pack, release

- The release builds the PTX column like any target, with the core's C library: `tools/ops/capi_build.sh --target
  sm_80 --mode identical|fast` (the release build on the CPU box, `tools/ops/capi_release_build_job.sh`, builds sm_80
  beside host, sm_89 and gfx942). It needs no GPU.
- `tools/ops/capi_wheel.py pack` puts `libmojolearn_core_sm_80_<mode>` into `mojolearn-nvidia` beside the native
  sm_89 libraries; `columns.json` names each library's column, and the adapter's selector loads the sm_80 library on
  an NVIDIA GPU with no native library of its own. Publication uploads the Linux core first, then the vendor
  packages, and the aggregate Linux `mojolearn` package last.

## Installed artifact qualification

The PTX column of the release's one verification is `ptx`: on the held NVIDIA pod, `bash
tools/release_core_columns.py job` runs `tools/ops/core_verify_column.sh` over `libmojolearn_core_sm_80_identical`
from the candidate's wheels after the native `cuda` column (docs/RELEASE_CHECKLIST.md, "The release's one
verification"). Every lane, its tamper test and the per-lane budget run; a missing, refused, divergent or timed-out
lane is a failure. The selected library (`sm_80`) and the physical device are recorded separately in the column's
evidence document.

(The old package's installed qualifier, `tools/release_installed_checks.sh qualify-identity` and its PTX selection
receipts, went with the old package and the old release graph: lane leftovers-tools, 2026-12-09; recoverable at
6911e48025.)

## Paper evidence

An installed PTX record can support an additional tested hardware
and driver configuration in the MLSys paper. Retain the GPU model, driver,
exact wheel bytes and their source commit, PTX selection and loaded-binding
hashes, reference-table hash, selected methods, fixtures, parts and verdicts.
Keep these as a dated evidence record; later code changes do not update it.
Archive rented-box outputs on the Mac and in R2 before teardown.

The paper's evidence is pinned separately in
`mlsys/results/measurement-sources.json`; PDF builds do not import new
results. Import and review a completed PTX record explicitly, add its
scoped identity result to the verification discussion and supporting
artifact, then rebuild the named and anonymous PDFs. Do not alter the
fixed historical verification totals or infer all-device coverage from one
new card. A qualification run supplies no new timing comparison for the
measurement boards or cost tables.
