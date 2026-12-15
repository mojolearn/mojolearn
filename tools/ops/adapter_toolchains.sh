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
#                                  Go, Rust, Julia, Lean and (for `brew`, Linux) Homebrew side by side (independent
#                                  downloads). One install at a time on
#                                  the box ($TC/.install.lock: two jobs' apt-get calls would fight over apt's lock).
#                                  Exit status 0 always: an adapter whose toolchain did not install reports it in its
#                                  own row. Go and Julia are downloaded on Linux only, for the box's CPU. On macOS
#                                  (the laptop) NOTHING is downloaded: the Go and Julia already on PATH are used
#                                  (Andrew, 2026-12-13; the URLs were fixed to linux x86_64, so on the laptop the Linux
#                                  binaries were unpacked into $TC, could not run, and stood first on PATH in front
#                                  of the system Go and Julia: neither adapter ran locally). Where apt-get does not
#                                  exist the system packages are not installed: a missing one is named and its
#                                  adapter reports it. flock is used where it exists.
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
    at_platform
    if [ -n "$AT_GO_PLAT" ]; then
        export PATH="$TC/go-$GO_VERSION/bin:$CARGO_HOME/bin:$ELAN_HOME/bin:$TC/julia-$JULIA_VERSION/bin:$TC/homebrew/bin:$PATH"
    else   # not Linux: the system Go and Julia, never a $TC copy (a Linux one may be left there from before)
        export PATH="$CARGO_HOME/bin:$ELAN_HOME/bin:$PATH"
    fi
}

# at_platform: sets AT_GO_PLAT (go.dev's <system>-<cpu>) and AT_JULIA_PATH / AT_JULIA_PLAT (julialang.org's directory
# and file suffix) on Linux; empty anywhere else, where the Go and Julia on PATH are used and nothing is downloaded.
at_platform() {
    AT_GO_PLAT="" AT_JULIA_PATH="" AT_JULIA_PLAT=""
    case "$(uname -s)-$(uname -m)" in
        Linux-x86_64)                AT_GO_PLAT=linux-amd64;  AT_JULIA_PATH=linux/x64;     AT_JULIA_PLAT=linux-x86_64 ;;
        Linux-aarch64 | Linux-arm64) AT_GO_PLAT=linux-arm64;  AT_JULIA_PATH=linux/aarch64; AT_JULIA_PLAT=linux-aarch64 ;;
    esac
}

at_toolchains_install() {
    local adapters=",$1," log=$2 pkgs=() tc_pids=() p f sudo=""
    at_wanted() { case "$adapters" in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
    mkdir -p "$TC"
    at_platform
    exec 5>> "$TC/.install.lock"
    command -v flock > /dev/null && flock 5
    { at_wanted cpp || at_wanted c; } && { command -v cmake > /dev/null || pkgs+=(cmake); command -v g++ > /dev/null || pkgs+=(g++); }
    at_wanted r && { command -v Rscript > /dev/null || pkgs+=(r-base r-base-dev); Rscript -e 'quit(status = !requireNamespace("testthat", quietly = TRUE))' > /dev/null 2>&1 || pkgs+=(r-cran-testthat); }
    at_wanted matlab && { command -v octave > /dev/null && command -v mkoctfile > /dev/null || pkgs+=(octave liboctave-dev); }
    [ "$(id -u)" = 0 ] || sudo="sudo"   # the box runs as root; a GitHub runner has passwordless sudo
    if [ "${#pkgs[@]}" -gt 0 ] && ! command -v apt-get > /dev/null; then
        echo "[toolchains] no apt-get on this machine; not installed: ${pkgs[*]} (those adapters will report it)"
    elif [ "${#pkgs[@]}" -gt 0 ]; then
        echo "[toolchains] apt: ${pkgs[*]}"
        { $sudo env DEBIAN_FRONTEND=noninteractive apt-get update -qq \
            && $sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${pkgs[@]}"; } >> "$log" 2>&1 \
            || echo "[toolchains] apt-get install ${pkgs[*]} failed ($log): those adapters will report it"
    fi
    if [ -z "$AT_GO_PLAT" ]; then
        echo "[toolchains] $(uname -s): no Go or Julia download; on PATH: $(command -v go || echo 'no go') $(command -v julia || echo 'no julia')"
    fi
    if at_wanted go && [ -n "$AT_GO_PLAT" ] && ! "$TC/go-$GO_VERSION/bin/go" version > /dev/null 2>&1; then
        ( curl -fsSL "https://go.dev/dl/go$GO_VERSION.$AT_GO_PLAT.tar.gz" -o "$TC/go-$GO_VERSION.tgz" \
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
    if at_wanted julia && [ -n "$AT_JULIA_PLAT" ] && ! "$TC/julia-$JULIA_VERSION/bin/julia" --version > /dev/null 2>&1; then
        ( curl -fsSL "https://julialang-s3.julialang.org/bin/$AT_JULIA_PATH/${JULIA_VERSION%.*}/julia-$JULIA_VERSION-$AT_JULIA_PLAT.tar.gz" \
            -o "$TC/julia-$JULIA_VERSION.tgz" && rm -rf "$TC/julia-$JULIA_VERSION" && mkdir -p "$TC/julia-$JULIA_VERSION" \
            && tar -C "$TC/julia-$JULIA_VERSION" --strip-components=1 -xzf "$TC/julia-$JULIA_VERSION.tgz" \
            && rm -f "$TC/julia-$JULIA_VERSION.tgz" ) >> "$log.julia" 2>&1 & tc_pids+=($!)
    fi
    if at_wanted lean && ! "$ELAN_HOME/bin/elan" --version > /dev/null 2>&1; then
        ( curl -fsSL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh \
            | sh -s -- -y --no-modify-path --default-toolchain none ) >> "$log.lean" 2>&1 & tc_pids+=($!)
    fi
    # brew (the install check of the Homebrew formula, tools/ops/install_checks.sh): on Linux Homebrew's own git
    # repository in $TC/homebrew (its documented "untar anywhere" install; the formula is a prebuilt archive with no
    # dependency, so no bottle is needed and the prefix is free), its first command fetching its Ruby; on macOS the
    # brew on PATH, nothing downloaded
    if at_wanted brew && [ -n "$AT_GO_PLAT" ] && ! "$TC/homebrew/bin/brew" --version > /dev/null 2>&1; then
        ( rm -rf "$TC/homebrew.x" && git clone -q --depth 1 https://github.com/Homebrew/brew "$TC/homebrew.x" \
            && rm -rf "$TC/homebrew" && mv "$TC/homebrew.x" "$TC/homebrew" \
            && HOMEBREW_NO_AUTO_UPDATE=1 HOMEBREW_NO_ANALYTICS=1 "$TC/homebrew/bin/brew" --version ) >> "$log.brew" 2>&1 & tc_pids+=($!)
    fi
    for p in ${tc_pids[@]+"${tc_pids[@]}"}; do wait "$p"; done
    for f in "$log".*; do [ -f "$f" ] && { echo "== $f"; cat "$f"; } >> "$log" && rm -f "$f"; done
    command -v flock > /dev/null && flock -u 5
    exec 5>&-
    return 0
}
