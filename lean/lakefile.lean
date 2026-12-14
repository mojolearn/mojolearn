/-
SPDX-License-Identifier: Apache-2.0

The Lake package of the Lean 4 adapter of Mojolearn (lane lean4, 2026-12-07; lean/README.md).

    python3 tools/ops/gen_adapters.py --lang lean     writes Mojolearn/Generated/ and StubFormsTyped.lean
    lake build                                        the library and the C shim (c/mojolearn_lean.c)
    bash tools/ops/adapter_forms.sh lean              the forms test over the stub library (from the repository)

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
dlopen at run time.

Its trace (lane r8-jrlo, round 8): the shim source, Lean's toolchain, and every file the object's constants come from:
the core's header and the generated header it includes (`mojolearn_estimators.h`: MOJOLEARN_SCHEMA_HASH, the
estimators' words), the generated words header beside the shim (`c/mojolearn_lean_words.h`: the manifest's vendor
words and the operations that change no state), and the generated Lean constants
(`schemaHash`, written by the same generator run). Round 8 reused a source tree across two commits: the trace held only the `.c` file, so Lake
REPLAYED an object built against the older header and the load refused the library ("built from estimator schema ...
but the adapter's header from schema ..."). Any change to these files now rebuilds the one object (one C file). -/
target mojolearn_lean_o pkg : FilePath := do
  let oFile := pkg.buildDir / "c" / "mojolearn_lean.o"
  let srcJob ← inputTextFile <| pkg.dir / "c" / "mojolearn_lean.c"
  let capi := pkg.dir / ".." / "src" / "capi"
  let deps : Array FilePath := #[capi / "mojolearn_core.h", capi / "mojolearn_estimators.h",
    pkg.dir / "c" / "mojolearn_lean_words.h",
    pkg.dir / "Mojolearn" / "Generated" / "Constants.lean"]
  let weakArgs := #["-I", (← getLeanIncludeDir).toString, "-I", capi.toString]
  buildO oFile srcJob weakArgs #["-fPIC", "-O2", "-std=c11", "-D_GNU_SOURCE"] "cc" do
    let mut trace ← getLeanTrace
    for dep in deps do  -- (four files, once per build)
      let depTrace : BuildTrace ← computeTrace (TextFilePath.mk dep)
      trace := trace.mix depTrace
    return trace

@[default_target]
lean_lib Mojolearn where
  roots := #[`Mojolearn]
  moreLinkObjs := #[mojolearn_lean_o]

-- (2026-12-14: the `lake test` driver and its Tests library, Tests/Main.lean's replay of the conformance cases over the
-- built core library, are deleted: the adapter's test is its forms test over the stub library, StubForms.lean and the
-- generated StubFormsTyped.lean, run by tools/ops/adapter_forms.sh)
