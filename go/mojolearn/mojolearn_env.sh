# SPDX-License-Identifier: Apache-2.0
# Source this file from bash or zsh before `go build`, `go test` or `go vet` of the Go package (or of a program
# that uses it):
#
#     . go/mojolearn/mojolearn_env.sh
#
# cgo cannot read environment variables inside `#cgo` lines, so the library's directories reach the compiler and
# the linker through the standard CGO_CFLAGS and CGO_LDFLAGS. This file builds them from the same variables the R
# package reads, checks each directory, and exports them; a missing one is named and nothing is exported:
#
#     MOJOLEARN_CAPI_DIR         the directory of mojolearn_core.h (the repository's capi/)
#     MOJOLEARN_LIB_DIR          the directory of libmojolearn_core (.so or .dylib)
#     MOJOLEARN_RUNTIME_LIB_DIR  the directory of libKGENCompilerRTShared and libAsyncRTMojoBindings, which
#                                libmojolearn_core finds through the rpaths of the program that loads it
#     MOJOLEARN_LIB_NAME         optional: the library to link, default mojolearn_core (the CPU column);
#                                a GPU column is mojolearn_core_<target>_<mode>, e.g. mojolearn_core_sm_89_identical
#
# The result is
#     CGO_ENABLED=1
#     CGO_CFLAGS="-I$MOJOLEARN_CAPI_DIR"
#     CGO_LDFLAGS="-L$MOJOLEARN_LIB_DIR -l$MOJOLEARN_LIB_NAME -Wl,-rpath,$MOJOLEARN_LIB_DIR -Wl,-rpath,$MOJOLEARN_RUNTIME_LIB_DIR"
#     (on Linux with -Wl,--disable-new-dtags before the rpaths)
# (directories without spaces: the go tool splits these variables at spaces).

mojolearn_go_env() {
    _ml_name="${MOJOLEARN_LIB_NAME:-mojolearn_core}"
    if [ -z "${MOJOLEARN_CAPI_DIR:-}" ] || [ ! -f "$MOJOLEARN_CAPI_DIR/mojolearn_core.h" ]; then
        echo "mojolearn: set MOJOLEARN_CAPI_DIR to the directory of mojolearn_core.h (the repository's capi/)" >&2
        return 1
    fi
    if [ -z "${MOJOLEARN_LIB_DIR:-}" ] || { [ ! -f "$MOJOLEARN_LIB_DIR/lib$_ml_name.so" ] &&
        [ ! -f "$MOJOLEARN_LIB_DIR/lib$_ml_name.dylib" ]; }; then
        echo "mojolearn: set MOJOLEARN_LIB_DIR to the directory of lib$_ml_name.so or lib$_ml_name.dylib" \
            "(pixi run capi-build writes build/capi/)" >&2
        return 1
    fi
    if [ -z "${MOJOLEARN_RUNTIME_LIB_DIR:-}" ] ||
        { [ ! -f "$MOJOLEARN_RUNTIME_LIB_DIR/libKGENCompilerRTShared.so" ] &&
            [ ! -f "$MOJOLEARN_RUNTIME_LIB_DIR/libKGENCompilerRTShared.dylib" ]; }; then
        echo "mojolearn: set MOJOLEARN_RUNTIME_LIB_DIR to the directory of libKGENCompilerRTShared and" \
            "libAsyncRTMojoBindings (the pixi environment's lib/)" >&2
        return 1
    fi
    # Linux: the core library's own dependencies (libKGENCompilerRTShared, libAsyncRTMojoBindings) are found through
    # the program's search path only when it is an old-style DT_RPATH; a DT_RUNPATH (what most linkers write by
    # default, --enable-new-dtags) serves the program's direct dependencies only. macOS resolves @rpath against the
    # whole load chain and its linker has no such flag.
    _ml_dtags=""
    if [ "$(uname -s)" = "Linux" ]; then
        _ml_dtags="-Wl,--disable-new-dtags "
    fi
    export CGO_ENABLED=1
    export CGO_CFLAGS="-I$MOJOLEARN_CAPI_DIR"
    export CGO_LDFLAGS="-L$MOJOLEARN_LIB_DIR -l$_ml_name ${_ml_dtags}-Wl,-rpath,$MOJOLEARN_LIB_DIR -Wl,-rpath,$MOJOLEARN_RUNTIME_LIB_DIR"
    unset _ml_name _ml_dtags
}

mojolearn_go_env
