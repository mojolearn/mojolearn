// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
//
// The Rust install check (tools/ops/install_checks.sh): src/main.rs of a fresh Cargo project, outside the repository,
// that depends on `mojolearn = "=<version>"` resolved from the .crate files `cargo publish --dry-run` made of the two
// crates at the commit (a directory source replacing crates.io; offline), with build.rs beside it (the rpaths), and
// links the release's core library from its native archive (MOJOLEARN_LIB_DIR: the archive's lib/, the one variable
// for a library outside the default places). One small fit and predict over the real library,
// the same fit in every language's install check: KMeans with 2 clusters and seed 0 over the 6 rows below. It prints
// what the library says it is (runtime_report: its version, vendor and schema hash), the column it runs on and the
// predicted rows; exit 1 on an error or when the prediction is not one label per row.
use mojolearn::{ArrayData, FunctionOutput, KMeans, MatrixView};

fn main() {
    if let Err(e) = run() {
        println!("INSTALL_CHECK error: {}", e.text());
        std::process::exit(1);
    }
}

fn run() -> mojolearn::Result<()> {
    let data: Vec<f32> = vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 10.0, 10.0, 10.0, 11.0, 11.0, 10.0];
    let x = MatrixView::new(&data, 6, 2)?;
    let mut model = KMeans::builder().n_clusters(2).random_state(0).build()?;
    model.fit(x)?;
    let labels = model.predict(x)?;
    let report = mojolearn::functions::runtime_report().call()?;
    // the core answers a JSON output as ONE TEXT value; its bytes (an array of U8) are read as the same text, so the
    // report line is the JSON document itself, never a Debug rendering (its escaped quotes hide the version)
    let text = match report.get("value") {
        Some(FunctionOutput::Text(t)) => t.clone(),
        Some(FunctionOutput::Texts(t)) => t.join(""),
        Some(FunctionOutput::Array(a)) => match a.data() {
            ArrayData::U8(bytes) => String::from_utf8_lossy(bytes).trim_end_matches('\0').to_owned(),
            other => format!("runtime_report's value is not text: {other:?}"),
        },
        other => format!("runtime_report's value is not text: {other:?}"),
    };
    println!("INSTALL_CHECK report {text}");
    println!("INSTALL_CHECK column {:?}", mojolearn::column()?);
    println!("INSTALL_CHECK rows {}", labels.as_slice().len());
    if labels.as_slice().len() != 6 {
        std::process::exit(1);
    }
    Ok(())
}
