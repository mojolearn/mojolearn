// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
//! Test whether samples differ: Welch's t test, the Mann-Whitney U test and an analysis of variance.
use mojolearn::functions::stats;
use mojolearn::{ArrayData, ArrayRef, FunctionOutput, Outputs};

/// The number an answer holds under `name`.
fn number(answer: &Outputs, name: &str) -> f64 {
    match answer.get(name) {
        Some(FunctionOutput::Scalar(v)) => *v,
        Some(FunctionOutput::Array(a)) => match a.data() {
            ArrayData::F64(v) => v[0],
            other => panic!("{name} is {other:?}"),
        },
        other => panic!("{name} is {other:?}"),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let treated = [8.0f64, 9.0, 10.0, 11.0, 12.0];
    let control = [1.0f64, 2.0, 3.0, 4.0, 5.0];

    let welch = stats::ttest_ind(&treated[..], &control[..]).equal_var(false).call()?;
    let ranks = stats::mannwhitneyu(&treated[..], &control[..]).call()?;
    let (one, two) = ([1.0f64, 2.0, 3.0], [4.0f64, 5.0, 6.0]);
    let groups = stats::f_oneway([ArrayRef::from(&one[..]), ArrayRef::from(&two[..])]).call()?;

    let (t, u, f) = (number(&welch, "statistic"), number(&ranks, "statistic"), number(&groups, "statistic"));
    println!("Welch t {t} p {} Mann-Whitney U {u} p {} F {f}", number(&welch, "pvalue"), number(&ranks, "pvalue"));
    // by hand: the means differ by 7 and the error of that is 1; all 25 pairs favour the treated; F is 13.5
    assert!((t - 7.0).abs() < 1e-4 && number(&welch, "pvalue") < 0.001);
    assert!((u - 25.0).abs() < 1e-9 && number(&ranks, "pvalue") < 0.01);
    assert!((f - 13.5).abs() < 1e-4);
    Ok(())
}
