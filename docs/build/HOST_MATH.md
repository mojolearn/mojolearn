# The owned host math (stage OWNED HOST MATH)

The CPU column is a column of the identity contract: within one version, `identical` mode returns the same bits on
every machine. Host code that calls the C99 math library (`log`, `log2`, `log10`, `sqrt`, ...) calls the machine's
libm, and libm's transcendental functions differ in the last bit between glibc versions, musl and Apple's libSystem.
The Mojo core's own `identical` code never calls libm: it reaches the exact routines of `checks/numerics.mojo`
(`tools/identity_math_lint.py`). The Mojo runtime libraries the C library loads and ships (libKGENCompilerRTShared,
libAsyncRTRuntimeGlobals, libAsyncRTMojoBindings, ...) are Modular's binaries, and they do call libm (for example
`log10` when the runtime formats a float, `sqrt` since MAX 26.7).

So the build owns the host math, as the old package's build did (`bindings/portable_math/`, deleted with `bindings/`
in e8b04101e1, restored 2026-12-09):

- **What it ships.** `libMojolearnMath.{so,dylib}`, built from `tools/ops/portable_math/portable_math.c` beside the
  core libraries: the `checks/numerics.mojo` log, log2 and exp polynomials (contraction off, only the explicit fma
  sites fuse), `log10` exact at every normal decimal power, `log2f` as the rounded double `log2`, the hardware square
  root (correctly rounded on both baselines), and exact bit operations for `frexp`, `ldexp`, `modf` and `lround`.
  Linux x86-64-v3 (armv8-a on ARM64 Linux) with no libc and no stack protector; macOS arm64 at the Apple M1 baseline, macOS 11. It imports
  nothing.
- **What the stage rewrites.** `tools/ops/host_math.py pin` renames each libm import in `NAMES` (`sqrt log log2
  log2f log10 frexp ldexp lround modf`) to its owned entry point (`sqrt` becomes `mojolearn_sqrt`), drops the libm
  dependency (ELF) and adds `libMojolearnMath` in its place (ELF: `DT_NEEDED libMojolearnMath.so` with `$ORIGIN`
  appended to the RUNPATH or RPATH, or a new DT_RPATH when it has neither, so the R, Go, C++ and MATLAB adapters'
  program DT_RPATH still finds a dev-tree core's runtime libraries; Mach-O: `@loader_path/libMojolearnMath.dylib`, then an ad-hoc re-sign). It runs on every `identical`
  library the build makes (`tools/ops/capi_build.sh` on the single library, `tools/ops/capi_split.py` on the front and
  every unit in its build worker, last of each library's gates and before `units.json` hashes it) and on every Mojo
  runtime library `tools/ops/capi_wheel.py pack` bundles. A library with nothing to rename is not written. libm is never dropped while it still serves an import:
  every undefined symbol the build host's libm defines (not only the C99 names: fenv, `nan`, ...) that the stage does
  not rename is refused first, and nothing is written.
- **What it costs at run time.** Nothing but the renamed call: the dynamic linker binds the import directly to the
  owned function. No wrapper, no table, no indirection beyond the PLT slot the libm call already used; the helper is
  loaded once with the library.
- **The audit.** `tools/ops/host_math.py` (at build time, with `nm` as a second read) and `tools/ops/capi_wheel.py
  audit` (on the packed bytes) refuse any `identical` library, split unit, the selector or a bundled runtime library
  that imports a C99 math function (`MATH_SYMBOLS`: every C99 entry point in its double, float and long double forms,
  and Apple's private `__sincosf_stret` family) or depends on libm, a bundled libm, and a shipped helper that does not
  export what the libraries import or that imports anything. A library of which no undefined symbol is read, a
  library on disk that `nm` cannot read, and a shipped `.so`/`.dylib` that is not an ELF or Mach-O image are refused
  too: an empty read proves nothing. Each refusal names its (library, symbol) pair. A name the
  stage does not rename fails closed: the fix is an owned body in `portable_math.c` and the name in `NAMES`, or, for
  the core's own code, a route through `checks/numerics.mojo`.
- **`fast`.** `fast` libraries are never renamed and never refused (recorded in the audit row), as the old build
  treated its `fast` sets: `fast` promises no bits across machines. The runtime libraries are shared by both modes and
  are always renamed.

## The switch

One stage, one switch: `MOJOLEARN_HOST_MATH_OWNED`, default `1` (on). With `0` nothing is built or renamed and the
audit alone runs, so an `identical` library that imports libm fails its build. A release never runs with it off:
`tools/ops/capi_wheel.py pack` and `tools/ops/capi_release_build_job.sh` refuse `0`. It never ships unprotected.

## An experiment build: the runtime libraries as supplied

`MOJOLEARN_RUNTIME_AS_SUPPLIED=1` (`tools/ops/runtime_supplied.py`; default off, and off nothing changes) makes a package
whose bundled runtime libraries are byte for byte the supplier's. It exists to answer one question: does any operation
need the redirect of the runtime's math imports for `identical` mode to return the same bits? The pack checks each file
against the sha256 in its package's own record and fails if they differ, lists them in `lib/runtime_supplied.json`, and
the audit prints `as supplied: not required` for each file it would otherwise refuse. The checks of our own libraries
do not change. On the CPU box: `tools/cpu_central.sh build <sha> --runtime-as-supplied`. Such a package is never
released: without the switch the audit refuses it, and the release tool refuses to run with the switch at `1`.

`MOJOLEARN_RUNTIME_AS_SUPPLIED=release` ships the same unchanged files in a release. It is set, for every step of one
release, only once the experiment has shown that no column needs the redirects. The release tool hands it to the Linux
build and packs macOS with it; the manifest in the wheel says `release`, so the publishing workflow's audit takes the
wheel without the switch; the audit refuses a release in which one platform ships the files as supplied and another
changed. The native command line, which is ours, keeps its owned host math. The table's last column holds for both values
except where it says otherwise.

Every place that handles a runtime library, and what the switch does there:

| Place | What it does with a runtime library | With the switch |
|---|---|---|
| `tools/ops/capi_wheel.py pack`, Linux and macOS | the only step that changes one: strip, search path, renamed math imports, signature | copies it, checks its sha256 |
| `tools/ops/capi_wheel.py audit` | refuses a platform math import, a libm dependency, an absolute search path | says so in one line per file, refuses nothing of these three |
| `tools/ops/capi_release_build_job.sh` | packs and audits on the CPU box | runs both with the switch; an experiment's CPU column takes and stores no earlier record, a release's does as always, by key (the runtime files' sha256 are in the keys) |
| `tools/release_tool/`, `.github/workflows/` | release and publish | `1` refused; `release` taken |
| `tools/ops/native_archive.py`, the R, Julia and MATLAB packages, the verify smoke, `tools/release_core_columns.py` | copy the wheel's `lib/` byte for byte | nothing to do: they carry what the wheel holds |
| `tools/ops/macos_floor.py` | reads the minimum macOS of each staged library | nothing to do: it writes nothing and reads the same number |
| `tools/ops/capi_build.sh`, `capi_split.py`, `unit_store.py`, `check_tiers.py` | rename, audit and repoint the libraries we build, never a runtime library | nothing to do |
| `tools/ops/cpu_box_checks_job.sh`, `native_checks_gpu_job.sh`, `core_verify_column.sh` over a checkout, `adapter_tests_job.sh` | load the runtime from the pixi environment | nothing to do: these runs have always used the libraries as supplied |
| `tools/ops/capi_gpu_gate_job.sh`, `install_checks.sh` | install the packages they are given | nothing to do: no check names the redirect or a renamed import |
| The adapters' loaders (Python, Lean, Julia, MATLAB, R) | open the two runtime libraries by full path, then the core library | nothing to do. The runtime's own dependencies are found through the search path its supplier gave it; the installed smoke and the install checks show whether that is enough |
| Homebrew, installing the formula on a user's Mac (`docs/release/HOMEBREW.md`) | gives every library of the formula its own longer install name and signs it again | outside our build and audit: the archive holds the supplier's files with `release`, and Homebrew changes them on the user's machine; whether a formula can leave these files alone is open |
| The programs linked against the core (Go, Rust, C++, Mojo) | find the runtime through the core library's `$ORIGIN` or `@loader_path` | as above |

So the redirect is only in packages. The native checks, the fault arms and the GPU device columns of a checkout run
without it, and the CPU column of a release, run over the packed libraries, runs with it, against one set of references.

## Build tools

LIEF 1.0.0 performs the rename: `pixi.toml` `[feature.pkg.pypi-dependencies] lief = "==1.0.0"`, a build tool only,
never a runtime dependency. `tools/ops/host_math.py require` finds a Python with it (`MOJOLEARN_HOST_MATH_PYTHON`, the
running interpreter, or the `pkg` environment, installed once with `pixi install --locked -e pkg`) and an optimized
`identical` build without it is refused in words before the compile. The laptop's `-O0` compile check
(`capi_build.sh --compile-check`) builds no library and needs none of this. The helper needs a C compiler (`$CC`, else
`cc`, `clang` on macOS). The wheel audit needs no tool; the build-time audit also reads every library with `nm` and refuses without it. The Linux release box job (`tools/ops/capi_release_build_job.sh`)
installs the `pkg` environment; the Apple workflow installs `default pkg`.

## Why the build rewrites toolchain output

AGENTS.md ("Wait for Mojo and Modular") forbids hand-rewriting compiler output; this stage, like the PTX `.rn` pin
(`docs/NVIDIA_PTX_IDENTITY.md`), is a named exception, because Mojo has no way to choose the host math its runtime
libraries link. The ask for Modular: **a way to supply or pin the host math library the runtime links** (or runtime
libraries that call no platform libm), so a library built with Mojo gives the same host bits on every machine. When
Modular ships it, this stage and `tools/ops/portable_math/` are deleted.
