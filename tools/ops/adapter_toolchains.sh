# shellcheck shell=bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/adapter_toolchains.sh -- sourced, never run. THE ADAPTERS' TOOLCHAINS on a box, ONE copy for the adapters'
# own tests (tools/ops/adapter_tests_job.sh) and the light forms tier (tools/ops/adapter_forms.sh) (lane w32-tools-audit,
# 2026-12-12: the forms tier had its own partial copy of the environment, without the pinned Rust toolchain, so on the
# box its rust unit ran rustup with no default toolchain, and Go, Julia and Lean were "skipped" wherever the adapters job
# had not installed them yet; box job cpc1-0101 read forms rc=1). The code moved here from adapter_tests_job.sh as it
# was (audit cicd-eval, 2026-12-10: CACHED BY VERSION).
#
#   at_toolchains_env              exports the toolchain homes, the pinned versions and the PATH (no install)
#   at_toolchains_install <a,b,..> <log>
#                                  installs what the named adapters need and the box lacks, once, kept in $TC (AGENTS.md
#                                  "Keep caches"): apt (CMake and g++ for c/cpp, R and testthat, Octave) in one call, then
#                                  Go, Rust, Julia and Lean side by side (independent downloads). One install at a time on
#                                  the box ($TC/.install.lock: two jobs' apt-get calls would fight over apt's lock).
#                                  Linux only (the box, a GitHub runner); exit status 0 always: an adapter whose toolchain
#                                  did not install reports it in its own row.
#   env AT_TOOLCHAINS (default /root/.cache/mojolearn-toolchains), AT_GO_VERSION (1.23.4), AT_JULIA_VERSION (1.11.2),
#       AT_RUST_VERSION (1.83.0: rust/Cargo.toml rust-version is 1.77, the floor; this is the version tested)
at_toolchains_env() {
    TC=${AT_TOOLCHAINS:-/root/.cache/mojolearn-toolchains}
    GO_VERSION=${AT_GO_VERSION:-1.23.4}
    JULIA_VERSION=${AT_JULIA_VERSION:-1.11.2}
    RUST_VERSION=${AT_RUST_VERSION:-1.83.0}
    export RUSTUP_HOME="$TC/rustup" CARGO_HOME="$TC/cargo" ELAN_HOME="$TC/elan" JULIA_DEPOT_PATH="$TC/julia-depot"
    export GOPATH="$TC/gopath" GOMODCACHE="$TC/gopath/pkg/mod" GOCACHE="$TC/gocache"
    export RUSTUP_TOOLCHAIN="$RUST_VERSION"   # cargo / rustc through rustup run the pinned toolchain
    export PATH="$TC/go-$GO_VERSION/bin:$CARGO_HOME/bin:$ELAN_HOME/bin:$TC/julia-$JULIA_VERSION/bin:$PATH"
}

at_toolchains_install() {
    local adapters=",$1," log=$2 pkgs=() tc_pids=() p f sudo=""
    at_wanted() { case "$adapters" in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
    mkdir -p "$TC"
    exec 5>> "$TC/.install.lock"; flock 5
    { at_wanted cpp || at_wanted c; } && { command -v cmake > /dev/null || pkgs+=(cmake); command -v g++ > /dev/null || pkgs+=(g++); }
    at_wanted r && { command -v Rscript > /dev/null || pkgs+=(r-base r-base-dev); Rscript -e 'quit(status = !requireNamespace("testthat", quietly = TRUE))' > /dev/null 2>&1 || pkgs+=(r-cran-testthat); }
    at_wanted matlab && { command -v octave > /dev/null && command -v mkoctfile > /dev/null || pkgs+=(octave liboctave-dev); }
    [ "$(id -u)" = 0 ] || sudo="sudo"   # the box runs as root; a GitHub runner has passwordless sudo
    if [ "${#pkgs[@]}" -gt 0 ]; then
        echo "[toolchains] apt: ${pkgs[*]}"
        { $sudo env DEBIAN_FRONTEND=noninteractive apt-get update -qq \
            && $sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${pkgs[@]}"; } >> "$log" 2>&1 \
            || echo "[toolchains] apt-get install ${pkgs[*]} failed ($log): those adapters will report it"
    fi
    if at_wanted go && ! "$TC/go-$GO_VERSION/bin/go" version > /dev/null 2>&1; then
        ( curl -fsSL "https://go.dev/dl/go$GO_VERSION.linux-amd64.tar.gz" -o "$TC/go-$GO_VERSION.tgz" \
            && rm -rf "$TC/go-$GO_VERSION" "$TC/go-$GO_VERSION.x" && mkdir -p "$TC/go-$GO_VERSION.x" \
            && tar -C "$TC/go-$GO_VERSION.x" -xzf "$TC/go-$GO_VERSION.tgz" && mv "$TC/go-$GO_VERSION.x/go" "$TC/go-$GO_VERSION" \
            && rm -rf "$TC/go-$GO_VERSION.x" "$TC/go-$GO_VERSION.tgz" ) >> "$log.go" 2>&1 & tc_pids+=($!)
    fi
    if at_wanted rust && ! "$CARGO_HOME/bin/rustup" run "$RUST_VERSION" cargo clippy --version > /dev/null 2>&1; then
        # rustup once (no default toolchain), then the pinned toolchain with clippy (the README's gate runs clippy)
        ( { "$CARGO_HOME/bin/rustup" --version > /dev/null 2>&1 \
              || curl -fsSL https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal --default-toolchain none; } \
          && "$CARGO_HOME/bin/rustup" toolchain install "$RUST_VERSION" --profile minimal -c clippy ) >> "$log.rust" 2>&1 & tc_pids+=($!)
    fi
    if at_wanted julia && ! "$TC/julia-$JULIA_VERSION/bin/julia" --version > /dev/null 2>&1; then
        ( curl -fsSL "https://julialang-s3.julialang.org/bin/linux/x64/${JULIA_VERSION%.*}/julia-$JULIA_VERSION-linux-x86_64.tar.gz" \
            -o "$TC/julia-$JULIA_VERSION.tgz" && rm -rf "$TC/julia-$JULIA_VERSION" && mkdir -p "$TC/julia-$JULIA_VERSION" \
            && tar -C "$TC/julia-$JULIA_VERSION" --strip-components=1 -xzf "$TC/julia-$JULIA_VERSION.tgz" \
            && rm -f "$TC/julia-$JULIA_VERSION.tgz" ) >> "$log.julia" 2>&1 & tc_pids+=($!)
    fi
    if at_wanted lean && ! "$ELAN_HOME/bin/elan" --version > /dev/null 2>&1; then
        ( curl -fsSL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh \
            | sh -s -- -y --no-modify-path --default-toolchain none ) >> "$log.lean" 2>&1 & tc_pids+=($!)
    fi
    for p in ${tc_pids[@]+"${tc_pids[@]}"}; do wait "$p"; done
    for f in "$log".*; do [ -f "$f" ] && { echo "== $f"; cat "$f"; } >> "$log" && rm -f "$f"; done
    flock -u 5; exec 5>&-
    return 0
}
