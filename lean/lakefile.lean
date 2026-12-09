/-
SPDX-License-Identifier: Apache-2.0

The Lake package of the Lean 4 adapter of Mojolearn (lane lean4, 2026-12-07; lean/README.md).

    python3 tools/ops/gen_adapters.py --lang lean     writes Mojolearn/Generated/ (the tests read the one case file,
                                                      ../src/capi/tests/conformance.cases)
    lake build                                        the library and the C shim (c/mojolearn_lean.c)
    MOJOLEARN_LIB_DIR=... lake test                   the tests (Tests/Main.lean); `lake test -- --shard i/n`

The C shim includes the core's header from the repository (../src/capi/mojolearn_core.h) and opens the core library at
run time with dlopen (MOJOLEARN_LIB_DIR, MOJOLEARN_RUNTIME_LIB_DIR, MOJOLEARN_LIB_NAME): nothing links against
libmojolearn_core, so `lake build` needs no built core. The generated modules are split into parts so that Lake
builds them on every core at once.
-/
import Lake
open Lake DSL System

package mojolearn where
  -- dlopen / dlsym (glibc before 2.34 keeps them in libdl; macOS accepts the flag)
  -- dlopen and threads are in the system library on macOS; Linux needs them named
  moreLinkArgs := if System.Platform.isOSX then #[] else #["-ldl", "-lpthread"]

/-- The one C file of the adapter, compiled against Lean's headers and the core's header (Lake 4.29: a custom target
linked through `moreLinkObjs`; `extern_lib` is deprecated). Building it needs no core library: the core is opened with
dlopen at run time. -/
target mojolearn_lean_o pkg : FilePath := do
  let oFile := pkg.buildDir / "c" / "mojolearn_lean.o"
  let srcJob ← inputTextFile <| pkg.dir / "c" / "mojolearn_lean.c"
  let capi := pkg.dir / ".." / "src" / "capi"
  let weakArgs := #["-I", (← getLeanIncludeDir).toString, "-I", capi.toString]
  buildO oFile srcJob weakArgs #["-fPIC", "-O2", "-std=c11", "-D_GNU_SOURCE"] "cc" getLeanTrace

@[default_target]
lean_lib Mojolearn where
  roots := #[`Mojolearn]
  moreLinkObjs := #[mojolearn_lean_o]

lean_lib MojolearnTests where
  globs := #[.submodules `Tests]

/-- `lake test`: the adapter's tests against the built core library (MOJOLEARN_LIB_DIR, opened at run time). -/
@[test_driver]
lean_exe tests where
  root := `Tests.Main
  -- (the C object comes with the Mojolearn library it imports: Lake 4.29 links an imported library's moreLinkObjs)
