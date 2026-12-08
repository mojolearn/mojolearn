/-
SPDX-License-Identifier: Apache-2.0

The Lake package of the Lean 4 adapter of Mojolearn (lane lean4, 2026-12-07; lean/README.md).

    python3 tools/ops/gen_adapters.py --lang lean     writes Mojolearn/Generated/ and Tests/ConformanceGenerated.lean
    lake build                                        the library and the C shim (c/mojolearn_lean.c)
    MOJOLEARN_LIB_DIR=... lake test                   the tests (Tests/Main.lean); `lake test -- --shard i/n`

The C shim includes the core's header from the repository (../capi/mojolearn_core.h) and opens the core library at
run time with dlopen (MOJOLEARN_LIB_DIR, MOJOLEARN_RUNTIME_LIB_DIR, MOJOLEARN_LIB_NAME): nothing links against
libmojolearn_core, so `lake build` needs no built core. The generated modules are split into parts so that Lake
builds them on every core at once.
-/
import Lake
open Lake DSL System

package mojolearn where
  -- dlopen / dlsym (glibc before 2.34 keeps them in libdl; macOS accepts the flag)
  moreLinkArgs := #["-ldl", "-lpthread"]

@[default_target]
lean_lib Mojolearn where
  roots := #[`Mojolearn]

lean_lib MojolearnTests where
  globs := #[.submodules `Tests]

/-- The one C file of the adapter, compiled against Lean's headers and the core's header. -/
target mojolearn_lean.o pkg : FilePath := do
  let oFile := pkg.buildDir / "c" / "mojolearn_lean.o"
  let srcJob ← inputTextFile <| pkg.dir / "c" / "mojolearn_lean.c"
  let capi := pkg.dir / ".." / "capi"
  let weakArgs := #["-I", (← getLeanIncludeDir).toString, "-I", capi.toString]
  buildO oFile srcJob weakArgs #["-fPIC", "-O2", "-std=c11", "-D_GNU_SOURCE"] "cc" getLeanTrace

extern_lib libmojolearn_lean pkg := do
  let o ← mojolearn_lean.o.fetch
  let name := nameToStaticLib "mojolearn_lean"
  buildStaticLib (pkg.nativeLibDir / name) #[o]

/-- `lake test`: the adapter's tests against the built core library (MOJOLEARN_LIB_DIR). -/
@[test_driver]
lean_exe tests where
  root := `Tests.Main
