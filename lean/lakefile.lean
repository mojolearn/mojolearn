/-
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors

The Lake package of the Lean 4 adapter of Mojolearn (lean/README.md; its release: docs/release/LEAN4.md).

    python3 tools/ops/gen_adapters.py --lang lean     writes Mojolearn/Generated/, StubFormsTyped.lean and c/*.h
    lake build                                        the library (the Lean modules)
    bash tools/ops/adapter_forms.sh lean              the forms test over the stub library (from the repository)

THE PACKAGE STANDS ALONE: everything it compiles is inside it (the C file and the two headers the generator writes
beside it, c/mojolearn_core.h and c/mojolearn_lean_words.h), so it builds as a Lake dependency required from this
repository with `/ "lean"`, reading nothing outside lean/. The generated modules are split into parts so that Lake
builds them on every core at once.

THE NATIVE LIBRARY (libmojolearn_core) is installed apart from the package and opened by the C file at run time with
dlopen (nothing links against it, so building the Lean modules needs no library). WHERE, found when the C file is
compiled (`mojolearnLibraryDir`, path checks only: nothing is downloaded or run), in the order of the Go and Rust
packages (go/mojolearn/runtime_library.go, rust/mojolearn-sys/build.rs):
  1. MOJOLEARN_LIB_DIR: the directory holding the library (the release's native archive unpacked anywhere: its lib/;
     or a development build);
  2. the Homebrew formula (`brew install mojolearn/tap/mojolearn`, keg-only): $HOMEBREW_PREFIX/opt/mojolearn/lib when
     HOMEBREW_PREFIX is set, else Homebrew's default prefix (/opt/homebrew on macOS, /home/linuxbrew/.linuxbrew on
     Linux);
  3. /opt/mojolearn/lib: the release's native archive unpacked into /opt/mojolearn with its top directory stripped.
None holds the library: the build stops with one message naming the three ways to get it. The directory found is
compiled into the C file (MOJOLEARN_LEAN_LIB_DIR), so a program built with the package finds the library at run time with
no variable and no library path (no rpath is needed: the library is opened by its full path, and it finds the Mojo
runtime libraries beside it by itself). At run time MOJOLEARN_LIB_DIR, when set, still comes first (development; a
library moved after the build). The directory is part of the object's trace (a traceArg): another directory rebuilds
the one C file.
-/
import Lake
open Lake DSL System

package mojolearn where
  -- dlopen / dlsym (glibc before 2.34 keeps them in libdl; macOS accepts the flag)
  -- dlopen and threads are in the system library on macOS; Linux needs them named
  moreLinkArgs := if System.Platform.isOSX then #[] else #["-ldl", "-lpthread"]

/-- The CPU library's file name on this platform: the library every installation has (the selector, beside it in the
same directory, picks a GPU library at run time, on the machine the program runs on: a vendor archive unpacked into
that directory is all a GPU needs, before or after the build). -/
def mojolearnLibraryFile : String :=
  if System.Platform.isOSX then "libmojolearn_core.dylib" else "libmojolearn_core.so"

/-- THE DIRECTORY OF THE NATIVE LIBRARY (the module note: MOJOLEARN_LIB_DIR, the Homebrew formula, /opt/mojolearn), as
an absolute path; the build stops naming the three ways when none holds the library. Homebrew's `opt` link is kept as
it is (never resolved to its versioned Cellar directory, which `brew upgrade` removes). -/
def mojolearnLibraryDir : FetchM FilePath := do
  if System.Platform.isWindows then
    error "mojolearn: the Mojolearn library is built for macOS on Apple silicon and Linux on x86-64 only"
  if let some given := (← IO.getEnv "MOJOLEARN_LIB_DIR").filter (· != "") then
    -- the explicit directory, as given (absolute, so that the program built finds it from any directory); the C file
    -- checks the library in it when it loads
    let dir : FilePath := given
    if dir.isAbsolute then
      return dir
    return (← IO.currentDir) / dir
  let mut places : Array FilePath := #[]
  if let some brew := (← IO.getEnv "HOMEBREW_PREFIX").filter (· != "") then
    places := places.push ((brew : FilePath) / "opt" / "mojolearn" / "lib")
  let brewDefault : FilePath := if System.Platform.isOSX then "/opt/homebrew/opt/mojolearn/lib"
    else "/home/linuxbrew/.linuxbrew/opt/mojolearn/lib"
  places := places.push brewDefault
  places := places.push ("/opt/mojolearn/lib" : FilePath)
  for dir in places do  -- (three path checks, once per build)
    if ← (dir / mojolearnLibraryFile).pathExists then
      return dir
  error <| String.intercalate "\n" [
    s!"mojolearn: no {mojolearnLibraryFile}: MOJOLEARN_LIB_DIR is not set, the Homebrew formula is not installed and /opt/mojolearn/lib holds no library.",
    "The Mojolearn library is installed apart from this package; one of:",
    "  1. Homebrew:  brew install mojolearn/tap/mojolearn",
    "  2. the release's native archive (mojolearn-<version>-<platform>.tar.gz, a file of the GitHub release at",
    "     https://github.com/mojolearn/mojolearn/releases) unpacked into /opt/mojolearn:",
    "       sudo mkdir -p /opt/mojolearn && sudo tar -xzf <archive> -C /opt/mojolearn --strip-components=1",
    "  3. that archive unpacked in a directory of your own, named by MOJOLEARN_LIB_DIR=<that directory>/lib",
    "then build again (lake build); see the package's README."]

/-- The one C file of the adapter, compiled against Lean's headers and the package's own copy of the core's header
(Lake 4.29: a custom target linked through `moreLinkObjs`; `extern_lib` is deprecated). Building it needs no core
library: the core is opened with dlopen at run time, from the directory `mojolearnLibraryDir` found (compiled in as
MOJOLEARN_LEAN_LIB_DIR) unless MOJOLEARN_LIB_DIR names another when the program runs.

Its trace (lane r8-jrlo, round 8): the C file, Lean's toolchain, every file the object's constants come from (the
package's copy of the core header, `c/mojolearn_core.h`: MOJOLEARN_SCHEMA_HASH and the C interface version; the
generated words header `c/mojolearn_lean_words.h`; the generated Lean constants, `schemaHash`, written by the same
generator run), and the compile arguments, the library's directory among them. Round 8 reused a source tree across two
commits: the trace held only the `.c` file, so Lake REPLAYED an object built against the older header and the load
refused the library ("built from estimator schema ... but the adapter's header from schema ..."). Any change to these
rebuilds the one object (one C file). -/
target mojolearn_lean_o pkg : FilePath := do
  let libDir := (← mojolearnLibraryDir).toString
  -- the directory goes into a C string literal through one compile argument (no shell): a quote or a backslash would
  -- end or change the literal, and a percent sign would be read as a conversion where the C file prints its refusal
  if libDir.any (fun c => c == '"' || c == '\\' || c == '%') then
    error s!"mojolearn: the library directory {libDir} holds a quote, a backslash or a percent sign; move the library"
  let oFile := pkg.buildDir / "c" / "mojolearn_lean.o"
  let srcJob ← inputTextFile <| pkg.dir / "c" / "mojolearn_lean.c"
  let deps : Array FilePath := #[pkg.dir / "c" / "mojolearn_core.h", pkg.dir / "c" / "mojolearn_lean_words.h",
    pkg.dir / "Mojolearn" / "Generated" / "Constants.lean"]
  let weakArgs := #["-I", (← getLeanIncludeDir).toString]
  let traceArgs := #["-fPIC", "-O2", "-std=c11", "-D_GNU_SOURCE", s!"-DMOJOLEARN_LEAN_LIB_DIR=\"{libDir}\""]
  buildO oFile srcJob weakArgs traceArgs "cc" do
    let mut trace ← getLeanTrace
    for dep in deps do  -- (three files, once per build)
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
