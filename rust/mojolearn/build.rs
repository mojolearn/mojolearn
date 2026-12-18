// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
//! The run-time search paths of the core library and the Mojo runtime (libmojolearn_core loads
//! @rpath/libKGENCompilerRTShared and @rpath/libAsyncRTMojoBindings, resolved against the loading image's rpaths), as
//! the R package's Makevars writes them. mojolearn-sys found both (DEP_MOJOLEARN_CORE_LIB_DIR, and
//! DEP_MOJOLEARN_CORE_RUNTIME_LIB_DIR only when the runtime is in another directory: its build.rs says where it looks).
//! Nothing is generated here.
//!
//! - This crate's own tests and examples get them as rpaths.
//! - A PROGRAM that depends on this crate cannot get them from here: cargo applies a build script's link arguments to
//!   its own package's targets only. So they are passed on (`links = "mojolearn"` in Cargo.toml) as
//!   DEP_MOJOLEARN_LIB_DIR and DEP_MOJOLEARN_RUNTIME_LIB_DIR to the build script of every crate that depends on this
//!   one, and the program's build.rs writes them as its rpaths (three lines: README "Building",
//!   rust/install_check/build.rs). Without that, the program finds the library through LD_LIBRARY_PATH /
//!   DYLD_LIBRARY_PATH.
//! - docs.rs: mojolearn-sys links nothing and gives no directory; nothing is emitted.
use std::env;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    for (key, passed_on) in [("DEP_MOJOLEARN_CORE_LIB_DIR", "lib_dir"), ("DEP_MOJOLEARN_CORE_RUNTIME_LIB_DIR", "runtime_lib_dir")] {
        println!("cargo:rerun-if-env-changed={key}");
        if let Ok(dir) = env::var(key) {
            // (rustc-link-arg, not -tests: -tests reaches the integration tests only, and the crate's own unit tests,
            // runtime.rs `stub_forms_handles`, were linked without the rpath and could not load the library)
            println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
            // DEP_MOJOLEARN_LIB_DIR / DEP_MOJOLEARN_RUNTIME_LIB_DIR for the crates that depend on this one
            println!("cargo:{passed_on}={dir}");
        }
    }
}
