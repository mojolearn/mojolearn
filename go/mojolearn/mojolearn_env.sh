# SPDX-License-Identifier: Apache-2.0
# THE EXPLICIT OVERRIDE of where the Go package finds the core library. A plain `go build` needs no setting when the
# library is installed by the Homebrew formula at Homebrew's default prefix or unpacked into /opt/mojolearn
# (runtime_library.go). Source this file from bash or zsh before `go build`, `go test` or `go vet` of the package (or
# of a program that uses it) for anything else: a development build, a Homebrew at another prefix, the native archive
# unpacked elsewhere, or a GPU library:
#
#     . "$(go env GOMODCACHE)/mojolearn.org/go/mojolearn@<version>/mojolearn_env.sh"   (or go/mojolearn/ in a checkout)
#
# cgo cannot read environment variables inside `#cgo` lines, so the library's directories reach the compiler and
# the linker through the standard CGO_CFLAGS and CGO_LDFLAGS. This file builds them, checks each directory, and
# exports them; a missing one is named and nothing is exported. Where, in order:
#
#     1. the variables (the same ones the R package reads):
#        MOJOLEARN_CAPI_DIR         the directory of mojolearn_core.h (an archive's include/, a checkout's src/capi/;
#                                   default: <MOJOLEARN_LIB_DIR>/../include when the header is there, so the archive
#                                   unpacked into a directory of one's own needs MOJOLEARN_LIB_DIR=<that directory>/lib
#                                   only, and no root)
#        MOJOLEARN_LIB_DIR          the directory of libmojolearn_core (.so or .dylib)
#        MOJOLEARN_RUNTIME_LIB_DIR  the directory of libKGENCompilerRTShared and libAsyncRTMojoBindings, which
#                                   libmojolearn_core finds through the rpaths of the program that loads it (default:
#                                   MOJOLEARN_LIB_DIR, where the archive and the formula keep them)
#     2. with neither MOJOLEARN_CAPI_DIR nor MOJOLEARN_LIB_DIR set: the Homebrew formula, `brew --prefix mojolearn`
#     3. else /opt/mojolearn (the release's native archive unpacked there)
#
#     MOJOLEARN_LIB_NAME   optional: the library to link, e.g. mojolearn_core_sm_89_identical; default: the one
#                          <lib dir>/mojolearn_select chooses (the identical library of the GPU present on THIS machine,
#                          when its vendor archive is unpacked into the same directory, else the CPU column
#                          mojolearn_core), or mojolearn_core where that program is absent (a hand-made directory). The
#                          release's native archive and the Homebrew formula carry the program, so a GPU needs no
#                          variable; the choice is made here, when the program is built, and a program built on a
#                          machine with no GPU links the CPU library. AMD only when named: a linked program must be
#                          started with MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE=1073741824 on AMD, so with no name
#                          the program answers the CPU library there and says so on stderr
#
# The result is
#     CGO_ENABLED=1
#     CGO_CFLAGS="-I<include dir>"
#     CGO_LDFLAGS="-L<lib dir> -l<library> -Wl,-rpath,<lib dir> -Wl,-rpath,<runtime lib dir>"
#     (on Linux with -Wl,--disable-new-dtags before the rpaths)
#     GOFLAGS with -tags=mojolearn_env added (it leaves runtime_library.go's default places out of the build, so the
#     library named here is the only one linked; a command line that gives -tags itself must name mojolearn_env too)
# (directories without spaces: the go tool splits these variables at spaces).

mojolearn_go_env() {
    _ml_capi="${MOJOLEARN_CAPI_DIR:-}"
    _ml_lib="${MOJOLEARN_LIB_DIR:-}"
    # the archive's and the formula's layout (include/ beside lib/): the library's directory alone names both
    if [ -z "$_ml_capi" ] && [ -n "$_ml_lib" ] && [ -f "$_ml_lib/../include/mojolearn_core.h" ]; then
        _ml_capi=$(cd "$_ml_lib/../include" && pwd) || _ml_capi=""
    fi
    if [ -z "$_ml_capi" ] && [ -z "$_ml_lib" ]; then
        # the Homebrew formula (keg-only: its opt directory, at whatever prefix this Homebrew has), else the archive's
        # default directory; `brew --prefix <formula>` answers the path even when it is not installed, so the header
        # decides
        _ml_prefix=""
        if command -v brew > /dev/null 2>&1; then
            _ml_prefix=$(brew --prefix mojolearn 2> /dev/null) || _ml_prefix=""
            [ -n "$_ml_prefix" ] && [ -f "$_ml_prefix/include/mojolearn_core.h" ] || _ml_prefix=""
        fi
        if [ -z "$_ml_prefix" ] && [ -f /opt/mojolearn/include/mojolearn_core.h ]; then
            _ml_prefix=/opt/mojolearn
        fi
        if [ -z "$_ml_prefix" ]; then
            echo "mojolearn: no Mojolearn library: set MOJOLEARN_LIB_DIR to the lib/ of the release's native archive" \
                "unpacked where you like (or MOJOLEARN_CAPI_DIR and MOJOLEARN_LIB_DIR for a build tree), or" \
                "brew install mojolearn/tap/mojolearn, or unpack the archive into /opt/mojolearn (go/mojolearn/README.md)" >&2
            unset _ml_capi _ml_lib _ml_prefix
            return 1
        fi
        _ml_capi="$_ml_prefix/include"
        _ml_lib="$_ml_prefix/lib"
        unset _ml_prefix
    fi
    _ml_rt="${MOJOLEARN_RUNTIME_LIB_DIR:-$_ml_lib}"
    # WHICH LIBRARY: adapters/select/mojolearn_select.c, the one place the rule lives for every adapter (an explicit
    # MOJOLEARN_LIB_NAME wins; else the installed identical GPU library whose device is present; else the CPU library;
    # else an error), run as the program tools/ops/capi_build.sh builds beside the libraries
    _ml_name="${MOJOLEARN_LIB_NAME:-}"
    # (an explicit name goes to the selector too, which refuses a name that is no installed library, as every
    # adapter's load does)
    if [ -n "$_ml_lib" ] && [ -x "$_ml_lib/mojolearn_select" ]; then
        _ml_name=$("$_ml_lib/mojolearn_select" "$_ml_lib" "$_ml_name") || { unset _ml_capi _ml_lib _ml_rt _ml_name; return 1; }
    fi
    _ml_name="${_ml_name:-mojolearn_core}"
    _ml_bad=""
    if [ -z "$_ml_capi" ] || [ ! -f "$_ml_capi/mojolearn_core.h" ]; then
        _ml_bad="set MOJOLEARN_CAPI_DIR to the directory of mojolearn_core.h (an archive's include/, a checkout's src/capi/)"
    elif [ -z "$_ml_lib" ] || { [ ! -f "$_ml_lib/lib$_ml_name.so" ] && [ ! -f "$_ml_lib/lib$_ml_name.dylib" ]; }; then
        _ml_bad="set MOJOLEARN_LIB_DIR to the directory of lib$_ml_name.so or lib$_ml_name.dylib (an archive's lib/; pixi run capi-build writes build/capi/)"
    elif [ ! -f "$_ml_rt/libKGENCompilerRTShared.so" ] && [ ! -f "$_ml_rt/libKGENCompilerRTShared.dylib" ]; then
        _ml_bad="set MOJOLEARN_RUNTIME_LIB_DIR to the directory of libKGENCompilerRTShared and libAsyncRTMojoBindings (an archive's lib/; for a build tree, the pixi environment's lib/)"
    fi
    # the build tag that leaves runtime_library.go's default places out (GOFLAGS: space-separated -flag=value words; a
    # second -tags word would replace the first, so a GOFLAGS that already sets tags is named instead)
    _ml_goflags="${GOFLAGS:-}"
    case " $_ml_goflags " in
        *mojolearn_env*) ;;
        *" -tags="* | *" --tags="*)
            [ -n "$_ml_bad" ] || _ml_bad="GOFLAGS already sets -tags ($_ml_goflags): add mojolearn_env to that list" ;;
        *) _ml_goflags="${_ml_goflags:+$_ml_goflags }-tags=mojolearn_env" ;;
    esac
    if [ -n "$_ml_bad" ]; then
        echo "mojolearn: $_ml_bad" >&2
        unset _ml_capi _ml_lib _ml_rt _ml_name _ml_bad _ml_goflags
        return 1
    fi
    # Linux: the core library's own dependencies (libKGENCompilerRTShared, libAsyncRTMojoBindings) are found through
    # the program's search path only when it is an old-style DT_RPATH; a DT_RUNPATH (what most linkers write by
    # default, --enable-new-dtags) serves the program's direct dependencies only (a build tree's library; the archive's
    # and the formula's find theirs through their own RUNPATH $ORIGIN). macOS resolves @rpath against the whole load
    # chain and its linker has no such flag.
    _ml_dtags=""
    if [ "$(uname -s)" = "Linux" ]; then
        _ml_dtags="-Wl,--disable-new-dtags "
    fi
    export CGO_ENABLED=1
    export CGO_CFLAGS="-I$_ml_capi"
    export CGO_LDFLAGS="-L$_ml_lib -l$_ml_name ${_ml_dtags}-Wl,-rpath,$_ml_lib -Wl,-rpath,$_ml_rt"
    export GOFLAGS="$_ml_goflags"
    unset _ml_capi _ml_lib _ml_rt _ml_name _ml_bad _ml_goflags _ml_dtags
}

mojolearn_go_env
