# Linking a Mojo program with the core library

The Mojo API (`src/mojo_api/`) is an adapter over the built C library, like every other language. It calls the
exported C functions of `libmojolearn_core` through `external_call` (`capi_extern.mojo`, generated from
`src/capi/mojolearn_core.h` and `mojolearn_estimators.h` by `tools/ops/adapter_templates/mojo_template.py`) and
imports nothing from `src/core/`, `src/capi/` or any family directory. Compiling a Mojo program that uses it compiles
that program and `src/mojo_api/` only; the core is the library built once by `tools/ops/capi_build.sh`.

## Build

From the repository root, with the variables every adapter reads (the adapter's test is its forms test over the stub
library, `src/mojo_api/tests/stub_forms.mojo`, built this way by `tools/ops/adapter_forms.sh`):

| Variable | What it names |
|---|---|
| `MOJOLEARN_LIB_DIR` | the directory holding `libmojolearn_core*.so` (Linux) or `.dylib` (macOS) |
| `MOJOLEARN_LIB_NAME` | `mojolearn_core` (the CPU column) or `mojolearn_core_<target>_<identical or fast>` |
| `MOJOLEARN_RUNTIME_LIB_DIR` | the Mojo runtime libraries the core links (`libKGENCompilerRTShared`, `libAsyncRTMojoBindings`) |

```sh
pixi run mojo build -j 1 -I src -o build/my_program \
    -Xlinker -L"$MOJOLEARN_LIB_DIR" -Xlinker -l"$MOJOLEARN_LIB_NAME" \
    -Xlinker -rpath -Xlinker "$MOJOLEARN_LIB_DIR" -Xlinker -rpath -Xlinker "$MOJOLEARN_RUNTIME_LIB_DIR" \
    my_program.mojo
build/my_program
```

- `-j 1`: one compiler thread per unit (AGENTS.md "One compiler thread per unit").
- No `-D` define of the core (`MOJOLEARN_COLUMN_CPU`, `MOJOLEARN_NUMERIC_IDENTICAL`, a GPU target): the column and the
  mode are the linked library's, read at run time (`capi_pack.mojo` `core_column`, mojolearn_core_column).
- The `-rpath` entries let the program find the library and the Mojo runtime at run time; `LD_LIBRARY_PATH`
  (Linux) or `DYLD_LIBRARY_PATH` (macOS) naming the same two directories does the same.
- A GPU column: `MOJOLEARN_LIB_NAME=mojolearn_core_sm_89_identical` (or another target and mode). For device='cpu' and
  for `identical` asked of a fast library, the library opens its sibling from its own directory: install the
  libraries side by side (capi/mojolearn_core.h "DEVICE AND NUMERIC MODE"); the program links only one.
- Expected compile time: seconds to a few minutes (the adapter, the generated estimator structs and the program);
  before this the same build compiled the whole core in one compiler process (about 56 GB and 90 minutes on a
  32-core box).

## Without a checkout

The release's native archive (`mojolearn-<version>-<platform>.tar.gz`) and the Homebrew formula carry the Mojo API
precompiled (`lib/mojo/mojo_api.mojoc`, made by `tools/ops/native_archive.py mojo` with `mojo precompile` of this
directory's modules) beside the library. A program imports it as from a checkout (`from mojo_api.estimators_generated
import KMeans`) with the archive's `lib/mojo` on the import path instead of `src`:

```sh
prefix=$HOME/mojolearn          # the archive unpacked with --strip-components=1 (or $(brew --prefix mojolearn))
lib=$(MOJOLEARN_LIB_NAME= "$prefix/lib/mojolearn_select" "$prefix/lib")   # the library to link (below)
mojo build -I "$prefix/lib/mojo" -o my_program \
    -Xlinker -L"$prefix/lib" -Xlinker -l"$lib" -Xlinker -rpath -Xlinker "$prefix/lib" \
    my_program.mojo
```

- The package is compiled code that is not yet specialized to a machine, so it serves every target, but only the Mojo
  version it was precompiled with can import it: the repository's pinned Mojo (`pixi.toml`, 1.2.0 today).
- The runtime libraries the program needs come from your Mojo toolchain, as for any Mojo program; the archive's
  `lib/` holds the same version's copies, which the library itself uses.
- WHICH LIBRARY. A program links ONE core library, chosen when it is built, on the machine that builds it.
  `lib/mojolearn_select <lib>` prints the one every adapter would choose: `MOJOLEARN_LIB_NAME` when set; else the
  `identical` library of the GPU present when that library is installed (unpack the release's NVIDIA or AMD archive
  into the same directory as the core one; on a Mac the archive holds the Metal libraries); else the CPU library
  `mojolearn_core`. A program built on a machine with no GPU links the CPU library. An AMD library only when named
  (`MOJOLEARN_LIB_NAME=mojolearn_core_gfx942_identical`): a program that links the core must be started with
  `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE=1073741824` on AMD, so with no name the program answers the CPU library
  there and says so on stderr.

## Binding cost

Each entry is an `@always_inline` wrapper of one `external_call` of the exported symbol. The dynamic linker binds
the symbol once, at load; a call is one direct call through the library's entry, with no lookup, allocation or copy
added per call. The handshake (`capi_pack.mojo` `capi_handshake`: the library's C interface version and schema hash
against the headers the adapter was generated from) calls the library once per process: its verdict is kept in one
process slot, so a later construction, load or verify run pays one slot fetch and one load.

## Regenerating

`python3 tools/ops/gen_adapters.py --lang mojo` writes `capi_extern.mojo` with the other generated files. An entry
the adapter starts calling is added to `EXTERN_CALLS` in the template; a header word it starts naming to
`EXTERN_WORDS`. Generation stops when either is not in the headers.
