# NVIDIA PTX: a normal target

Andrew 2026-10-10: PTX is a normal target; no flag.

## Distribution layout

`mojolearn-nvidia` carries the C library's NVIDIA libraries (the list is `tools/ops/release_targets.py`):
`libmojolearn_core_sm_89_identical` (native cubins, Ada: L40S, L40, RTX 4090, RTX 6000 Ada) and the PTX libraries
`libmojolearn_core_sm_80_<mode>` and `libmojolearn_core_sm_75_<mode>` in both modes; all of them travel in one
compressed archive (`tools/ops/packed_sets.py`). There
is one `fast` library for every NVIDIA GPU of sm_80 or newer, the sm_80 one: the sm_89 `fast` set held PTX only, and
every module of it equalled one of the sm_80 `fast` set byte for byte once the `.target` line was masked (release build
cpc1-0020, 2026-12-16), so the driver compiles the same code for the card either way; it was 84 MB of a wheel over
PyPI's limit and is no longer built (`tools/ops/capi_wheel.py` MODES_OF). Every library lands in `mojolearn/lib/`,
stripped of its unneeded symbols, and `mojolearn/lib/columns.json` names each library's column.

## What the loader does

Every adapter asks one selector which library to open, `adapters/select/mojolearn_select.c`:

1. An explicit choice wins: the adapter's argument, else `MOJOLEARN_LIB_NAME` (for example
   `mojolearn_core_sm_80_identical`). It must be a library `columns.json` lists.
2. Else, on an NVIDIA device, the library built for the device's own compute capability (`sm_<major><minor>`) in the
   asked mode, else the PTX library of the highest target at or below that capability (a row of `columns.json` whose
   `code` is `ptx`; the driver compiles PTX for the card it is on, so a PTX library built for `sm_NN` serves that
   capability and every newer one; a cubin library serves its own target only). So `identical` on an Ada card
   (sm_89) is `mojolearn_core_sm_89_identical`, and on an A100 (sm_80), an A10 or A40 (sm_86), an H100 or H200
   (sm_90) or a Blackwell card (sm_100, sm_120) it is `mojolearn_core_sm_80_identical`. With
   `MOJOLEARN_NUMERIC_MODE=fast` the same rule over the `fast` libraries answers `mojolearn_core_sm_80_fast` on every
   such card, an sm_89 card included (there is no sm_89 `fast` library). Below the lowest PTX target no NVIDIA
   library answers: `identical` takes the CPU library and `fast` is refused (`tools/tests/test_select_choice.py`).
3. Else the CPU library (`mojolearn_core`).

The probe asks the driver only (`libcuda.so.1`: the device count and compute capability) and loads no Mojolearn
code. There is no flag, no admission record and no local qualification step.

## Identity: one NVIDIA verification, and why it stands for every NVIDIA library

AGENTS.md "One verification per vendor, however many devices it supports" (Andrew, 2026-12-20). NVIDIA's one column of
the release's verification, `cuda`, runs the library `tools/ops/release_targets.py` `VERIFY` names:
`libmojolearn_core_sm_80_identical`, the PTX library, because it is the file every NVIDIA card but an Ada one loads
(Andrew, 2026-11-05: PTX is what most NVIDIA cards run). It is a column of the core verify like every other
(`tools/ops/core_verify_column.sh --target sm_80`): in `identical` mode it must give the same digest as every other
column for every lane; the references are recorded from the CPU column (`python3 tools/ops/gen_verify_table.py
--record`). A mismatch is a bug to fix in the PTX code generation, never a reason to rerun.

The other NVIDIA `identical` libraries get no verification. What makes the one stand for them is checked from the
bytes of every release, not argued:

- **The same device program.** `tools/ops/ptx_contract.py` `program_digest` is the digest of a library's PTX modules
  with their `.version` and `.target` lines masked (the two directives that say what a module was compiled for, never
  an instruction of it). `tools/ops/capi_wheel.py` `same_program_problems` refuses to pack, and the wheel audit
  refuses, a release in which a unit of an unverified NVIDIA `identical` library is not the device program of the
  same unit of the verified library. A PTX library's program (sm_75) is read from its shipped bytes. The native
  library's (sm_89) is read by its build, in `tools/ops/capi_split.py`, after the `.rn` pin and before the cubin stage
  writes machine code over the PTX, and recorded in the unit's row of `units.json`, which ships.
- **A PTX library on another card** (the verified file itself on an A100 or an H100; the sm_75 file on a T4): the
  user's driver compiles the same instructions. Every float `mul` / `add` / `sub` in them carries `.rn` and no
  approximate instruction is admitted (`tools/ops/ptx_contract.py`: `rewrite_ptx`, and the audit `errors_of`, which
  fails the build), so no assembler may contract or approximate them (items 1 and 3 below).
- **The native sm_89 library on an Ada card**: its machine code is made from that same program by the pinned ptxas
  12.5.82 with `--fmad=false` (`tools/ops/cubin_contract.py` `PTXAS_FLAGS`), and its audit refuses a library that
  leaves the driver anything to compile (`audit_bytes`, `set_errors`).

The verification machine is an L40S, an Ada card: with no library named it loads the sm_89 library. The gate requires
exactly that choice of the installed package (`CAPI_EXPECT_AUTO`), runs the quick verify of that library in the
installed smoke and runs the device column's native checks beside it (`tools/ops/capi_gpu_gate_job.sh`). The one
verification names the sm_80 library (`MOJOLEARN_LIB_NAME`), and its evidence document records the library and the
card.

## Where PTX codegen can differ from the native libraries

The native library is compiled ahead of time; the PTX library is compiled by the user's driver. These are the places
the two can produce different bits. Item 1 and item 3 are held by the build: every `identical` NVIDIA library
(`sm_80` and `sm_89`, single or split) goes through `tools/ops/ptx_contract.py pin` right after its compile
(`tools/ops/capi_build.sh`, `tools/ops/capi_split.py`), which gives every plain f32/f64 `mul` / `add` / `sub` its
`.rn` spelling in place and refuses a library that still carries a plain float op or an approximate instruction
(restored 2026-12-09 from the old package's `bindings/linux/ptx_contract.py`, which went with `bindings/`). Items 2
and 4 are held by the kernels' source. The native sm_89 `identical` library then goes through
`tools/ops/cubin_contract.py` (the old `bindings/linux/cubin_contract.py`): every module is compiled at build time by
the pinned ptxas 12.5.82 with `--fmad=false` and shipped as a fatbin over its PTX, so the user's driver compiles
nothing for it; the sm_80 library stays PTX on purpose and is held by the `.rn` pin alone.

### The .rn pin (a decision for Andrew)

The pin is one named build stage, "PTX .rn PIN", with one switch, `MOJOLEARN_PTX_RN_PIN` (default 1, on, as the old
build ran it unconditionally). It rewrites the compiler's PTX output in place, which AGENTS.md "Wait for Mojo and
Modular" otherwise forbids ("Do not hand-rewrite compiler output"); it was the standing, measured protection of the
NVIDIA identity contract before the old package went, so it is kept on until Andrew decides. With the switch at 0
nothing is rewritten and the audit alone runs: an `identical` NVIDIA library whose PTX still carries a contractable
plain float op FAILS its build, never ships unprotected. `fast` libraries are never rewritten. The Modular feature
that would replace it: a compiler option that emits the explicit rounding modifier (`.rn`) on every plain f32/f64
`mul` / `add` / `sub` in NVPTX output WITHOUT turning off LLVM's own contraction of `a*b + c` before PTX exists
(today `--fp-mode contract=off` does both, which changes `identical` bits on every column).

1. **Contraction (FMA).** The driver JIT compiles with fmad on, so a plain `mul.f32` feeding a plain `add.f32` may
   become one `fma.rn.f32`. Only instructions spelled `.rn` are never contracted by ptxas. A divergence here means a
   plain float `mul` / `add` / `sub` the native build did not contract, or an explicit `fma` in the source that the
   native path reads differently.
2. **Flush to zero (ftz).** `.ftz` variants flush subnormal inputs and results to zero. The two paths must agree on
   every `.ftz` spelling; a driver default or a `-ftz` JIT option that differs from the native build flushes
   subnormals on one side only. Look for `.ftz` in the PTX and the denormal mode of the native build.
3. **Approximate math.** `rcp.approx`, `sqrt.approx`, `rsqrt.approx`, `ex2.approx`, `lg2.approx`, `sin.approx`,
   `cos.approx`, `tanh.approx` and `div.approx`/`div.full` are implementation-defined: their results can change
   between the ptxas that built the native library and the user's driver, and between driver versions. `identical`
   kernels must use the IEEE-rounded forms (`div.rn`, `sqrt.rn`, `rcp.rn`) or the owned math library; an approximate
   instruction in an `identical` kernel is the first suspect for a divergent part.
4. **Target differences.** The PTX libraries target sm_80 and sm_75; the native library targets sm_89. Code paths
   keyed on the architecture at compile time (warp-level or tensor-core instructions, `__nanosleep`, async copies)
   can take a different branch, and a different fold order changes bits. `identical` kernels must not key their
   arithmetic on the architecture, and the build holds them to it: a library whose device program is not the
   verified library's is refused at pack (`same_program_problems`, above).

## Build, pack, release

- The release builds every NVIDIA target of `tools/ops/release_targets.py` like any target, with the core's C
  library: `tools/ops/capi_build.sh --target sm_80 --mode identical|fast` (the release build on the CPU box,
  `tools/ops/capi_release_build_job.sh`, builds the list: host, sm_75, sm_80, sm_89 `identical` and gfx942). It needs
  no GPU.
- `tools/ops/capi_wheel.py pack` puts `libmojolearn_core_sm_80_<mode>` into `mojolearn-nvidia` beside the native
  sm_89 `identical` library, each stripped (`strip --strip-unneeded`, before `patchelf`); `columns.json` names each
  library's column, and the adapter's selector loads the sm_80 library on an NVIDIA GPU with no native library of its
  own in the asked mode. Publication uploads the Linux core first, then the vendor
  packages, and the aggregate Linux `mojolearn` package last.

## Installed artifact qualification

NVIDIA has ONE column in the release's one verification, `cuda` (AGENTS.md "One verification per vendor, however
many devices it supports", 2026-12-20), and it runs the PTX library, the one most NVIDIA cards run: the library
`tools/ops/release_targets.py` VERIFY names, `libmojolearn_core_sm_80_identical`. On the held NVIDIA pod, `bash
tools/release_core_columns.py job` runs `tools/ops/core_verify_column.sh` over it from the candidate's wheels
(docs/RELEASE_CHECKLIST.md, "The release's one verification"). Every lane, its tamper test and the per-lane budget
run; a missing, refused, divergent or timed-out lane is a failure. The selected library (`sm_80`) and the physical
device are recorded separately in the column's evidence document. The other NVIDIA libraries (the native sm_89 one,
the sm_75 PTX one) are built from the same source and get no verification of their own; the gate imports the pod's
own library (sm_89) and runs a quick verify of it as part of the installed smoke.

(The old package's installed qualifier, `tools/release_installed_checks.sh qualify-identity` and its PTX selection
receipts, went with the old package and the old release graph: lane leftovers-tools, 2026-12-09; recoverable at
6911e48025.)

## Paper evidence

An installed PTX record can support an additional tested hardware
and driver configuration in the MLSys paper. Retain the GPU model, driver,
exact wheel bytes and their source commit, the selected library and its sha256,
and the core verify's evidence document for the column.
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
