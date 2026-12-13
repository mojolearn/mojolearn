// SPDX-License-Identifier: Apache-2.0
//! Finds libmojolearn_core and emits the link lines. Nothing is generated at build time: src/lib.rs is generated
//! once from capi/mojolearn_core.h by `python3 tools/ops/gen_adapters.py --lang rust`.
//!
//! The same environment variables as the R package (r/mojolearn/configure):
//!   MOJOLEARN_LIB_DIR          the directory holding libmojolearn_core.so (Linux) or .dylib (macOS)
//!   MOJOLEARN_RUNTIME_LIB_DIR  the directory holding the Mojo runtime libraries the core library loads by @rpath
//!                              (libKGENCompilerRTShared, libAsyncRTMojoBindings): <repo>/.pixi/envs/default/lib
//!   MOJOLEARN_LIB_NAME         (optional) the core library to link: mojolearn_core (the CPU column, the default) or
//!                              mojolearn_core_<target>_<identical|fast> (a GPU column, tools/ops/capi_build.sh)
//! MOJOLEARN_CAPI_DIR (the header's directory) is not needed: the declarations were generated from the header.
//!
//! EVERY cargo command runs this script, `cargo clippy`, `cargo check` and `cargo doc` included (cargo gives a build
//! script no word for "only checking"), so each needs the same environment as `cargo build`. rust/.cargo/config.toml
//! gives the repository's defaults ([env], relative to rust/: ../build/capi and ../.pixi/envs/default/lib), so every
//! cargo command run in rust/ finds them with nothing exported; an exported variable overrides its default.
use std::env;
use std::path::Path;

/// Stops the build with one clear message naming what is missing and how to give it (no panic backtrace).
fn fail(message: &str) -> ! {
    eprintln!(
        "mojolearn-sys: {message}\n  set MOJOLEARN_LIB_DIR (the directory of libmojolearn_core) and \
         MOJOLEARN_RUNTIME_LIB_DIR (the directory of libKGENCompilerRTShared and libAsyncRTMojoBindings, \
         <repo>/.pixi/envs/default/lib) for EVERY cargo command (build, test, clippy, check, doc: each runs this \
         script), or build the core library where rust/.cargo/config.toml looks by default (<repo>/build/capi); \
         optionally MOJOLEARN_LIB_NAME (mojolearn_core, or mojolearn_core_<target>_<identical|fast>); see \
         rust/README.md"
    );
    std::process::exit(1);
}

fn var(name: &str) -> Option<String> {
    env::var(name).ok().filter(|v| !v.is_empty())
}

/// mojolearn_core, or mojolearn_core_<target>_<identical|fast> with target metal, sm_<digits> or gfx<digits> (the
/// names r/mojolearn/configure accepts).
fn is_core_name(name: &str) -> bool {
    if name == "mojolearn_core" {
        return true;
    }
    let Some(rest) = name.strip_prefix("mojolearn_core_") else { return false };
    let target = match rest.strip_suffix("_identical").or_else(|| rest.strip_suffix("_fast")) {
        Some(t) => t,
        None => return false,
    };
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    target == "metal"
        || target.strip_prefix("sm_").is_some_and(digits)
        || target.strip_prefix("gfx").is_some_and(digits)
}

fn has_library(dir: &Path, stem: &str) -> bool {
    dir.join(format!("{stem}.so")).is_file() || dir.join(format!("{stem}.dylib")).is_file()
}

fn main() {
    for name in ["MOJOLEARN_LIB_DIR", "MOJOLEARN_RUNTIME_LIB_DIR", "MOJOLEARN_LIB_NAME"] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    println!("cargo:rerun-if-changed=build.rs");
    let lib_dir = var("MOJOLEARN_LIB_DIR").unwrap_or_else(|| fail("MOJOLEARN_LIB_DIR is not set"));
    let runtime_dir = var("MOJOLEARN_RUNTIME_LIB_DIR").unwrap_or_else(|| fail("MOJOLEARN_RUNTIME_LIB_DIR is not set"));
    // a library installed or removed changes the choice below
    println!("cargo:rerun-if-changed={lib_dir}/columns.json");
    // WHICH LIBRARY: adapters/select/mojolearn_select.c, the one place the rule lives for every adapter (an explicit
    // MOJOLEARN_LIB_NAME wins; else the installed identical GPU library whose device is present; else the CPU library;
    // else an error), run here as the program tools/ops/capi_build.sh builds beside the libraries
    let lib_name = var("MOJOLEARN_LIB_NAME").unwrap_or_else(|| {
        let select = Path::new(&lib_dir).join("mojolearn_select");
        if !select.is_file() {
            return "mojolearn_core".to_owned();
        }
        match std::process::Command::new(&select).arg(&lib_dir).output() {
            Ok(out) if out.status.success() => String::from_utf8_lossy(&out.stdout).trim().to_owned(),
            Ok(out) => fail(String::from_utf8_lossy(&out.stderr).trim()),
            Err(e) => fail(&format!("cannot run {}: {e}", select.display())),
        }
    });
    if !is_core_name(&lib_name) {
        fail(&format!(
            "MOJOLEARN_LIB_NAME '{lib_name}' is not a core library name (mojolearn_core, or \
             mojolearn_core_<target>_<identical|fast>)"
        ));
    }
    let lib = Path::new(&lib_dir);
    if !has_library(lib, &format!("lib{lib_name}")) {
        fail(&format!("no lib{lib_name}.so or .dylib in {lib_dir}"));
    }
    let runtime = Path::new(&runtime_dir);
    for rt in ["libKGENCompilerRTShared", "libAsyncRTMojoBindings"] {
        if !has_library(runtime, rt) {
            fail(&format!("no {rt}.dylib or .so in {runtime_dir}"));
        }
    }
    // absolute directories: they are also the run-time search paths (rpaths) of the test and example binaries
    let lib_dir = lib.canonicalize().unwrap_or_else(|_| lib.to_path_buf());
    let runtime_dir = runtime.canonicalize().unwrap_or_else(|_| runtime.to_path_buf());
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib={lib_name}");
    println!("cargo:rustc-env=MOJOLEARN_LINKED_LIBRARY={lib_name}");
    // for the crates that depend on this one directly (`links`): DEP_MOJOLEARN_CORE_LIB_DIR and _RUNTIME_LIB_DIR
    println!("cargo:lib_dir={}", lib_dir.display());
    println!("cargo:runtime_lib_dir={}", runtime_dir.display());
}
