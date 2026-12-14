# The contraction census

`mojo build` contracts `a*b + c` into one fused multiply-add by default (`--fp-mode contract=fast`). In `identical`
mode no result may depend on that choice: every multiply that feeds an add is written either as an explicit fused
multiply-add or as the pinned product of `src/checks/numerics.mojo`, which no backend can fuse (IDENTITY_PATHS.md,
"one definition of the pinned product"). A bare `a * b + c` on an `identical` path is a defect even when every
backend fuses it today, and so is a pinned product spelled in a form LLVM sees through: on 2026-12-14 the NVIDIA
pinned multiply spelled `fma(a, b, -0.0)` was folded to a plain multiply and fused with the add after it, and the
cheby1 band-pass design differed from the host column by one unit in the last place (`signal_check`, GPU job
nvc1-0003).

## What the census proves

`tools/ops/contraction_census.py` builds the assembly of every library unit of the split C library
(`tools/ops/capi_units.json`: the front and its family units, staged and flagged exactly as
`tools/ops/capi_split.py build` does) twice: with the default contraction and with `--fp-mode contract=off`. It then
compares, per function (host assembly) and per kernel (the PTX or AMDGCN the GPU targets write), the count of fused
multiply-adds. A function or kernel whose counts differ is a CONTRACTION SITE: an expression whose bits rest on the
compiler's contraction choice. In PTX it also counts plain `mul.f32/f64` results consumed by a plain `add/sub`, which
ptxas may fuse on its own, on the PTX as the library ships it (after the `.rn` pin of `tools/ops/ptx_contract.py`).

A clean census is a static check of the claim "`identical` arithmetic does not depend on the contraction mode" for
the targets it built: `host` (the box's x86-64-v3 CPU column, or apple-m1 on a Mac), `sm_80` and `sm_89` (PTX),
`gfx942` (AMDGCN). It is the only check that tells an intended `fma.rn` from one LLVM fused: the PTX and cubin audits
read the shipped bytes, where the two look the same.

What it does not see:

- Metal. The Apple compiler runs in the driver; `tools/ops/air_contract.py` audits the AIR for fast-math flags, not for
  fusion. The Metal half of the claim is the column comparison: the Metal library built with `--fp-mode contract=off`
  compared against the release columns.
- What ptxas or the AMD assembler do after the text the census reads (the sm_89 library ships cubin compiled by the
  pinned ptxas with `--fmad=false`, `tools/ops/cubin_contract.py`).
- Code reached only under a define the build did not pass (`--define` adds an arm).
- A kernel compiled into an `identical` library but reached only under `fast`: listed FAST-ONLY by the census's own
  table, never counted as a site.

## How the orchestrator runs it

On the CPU box, as a queue job (results persisted to R2):

    MOJOLEARN_ORCHESTRATOR=1 tools/cpu_central.sh census <sha> [--targets host,sm_89] [--only front,stats] [--debug]
    tools/cpu_central.sh summary <id>

`tools/ops/contraction_census_job.sh` builds every target x {default, off} x unit in one pool under the box's build
lock (one compiler thread per unit, units side by side up to the cores and the memory), compares each target and
writes `SUMMARY.md`: line 4 is `result: clean | sites | red`, then the sites per unit and the busy cores of total.
`--debug` also builds with line tables and runs `locate`, which names the source line of every site. About 20 minutes
per target on 32 cores.

By hand, on a machine that may compile:

    python3 tools/ops/contraction_census.py build --out DIR --target host --mode default,off
    python3 tools/ops/contraction_census.py compare DIR/host/default DIR/host/off --json sites.json

The tool's own tests (`tools/tests/test_contraction_census.py`, through `tools/run_tool_tests.sh`) and
`python3 tools/ops/contraction_census.py --self-test` compile nothing.

## A site

Fix it in the source: write the fused multiply-add explicitly where it is meant, or use the pinned product where two
roundings are meant, on every column together (bits change). A site that was read and found not to reach `identical`
bits is listed with its reason in `tools/ops/contraction_census_allow.tsv`; the goal is that file with no entry.
