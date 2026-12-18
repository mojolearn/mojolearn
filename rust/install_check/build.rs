// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
//
// build.rs of the Rust install check's program (tools/ops/install_checks.sh), and the three lines any program that
// uses the `mojolearn` crate adds (its README, "Building"): the directories where mojolearn-sys found the library,
// which the `mojolearn` crate passes on, written into the program as rpaths, so it runs with no LD_LIBRARY_PATH or
// DYLD_LIBRARY_PATH. (A library crate cannot do this for a program: cargo applies a build script's link arguments to its
// own package only.)
fn main() {
    for key in ["DEP_MOJOLEARN_LIB_DIR", "DEP_MOJOLEARN_RUNTIME_LIB_DIR"] {
        if let Ok(dir) = std::env::var(key) {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
        }
    }
}
