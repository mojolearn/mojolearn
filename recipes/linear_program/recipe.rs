// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
//! Solve a small linear program and read which constraints are tight.
use mojolearn::functions::optimize;
use mojolearn::{ArrayData, ArrayRef, Outputs};

/// The float64 array an answer holds under `name`.
fn values(answer: &Outputs, name: &str) -> Vec<f64> {
    match answer.array(name).map(|a| a.data()) {
        Some(ArrayData::F64(v)) => v.clone(),
        other => panic!("{name} is {other:?}"),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cost = [-1.0f64, -2.0]; // minimize -x1 - 2 x2, that is, maximize x1 + 2 x2
    let limits = [1.0f64, 1.0, 1.0, 3.0]; // x1 + x2 <= 4 and x1 + 3 x2 <= 6, both x >= 0
    let bounds_above = [4.0f64, 6.0];

    let result = optimize::linprog(&cost[..])
        .a_ub(ArrayRef::new(&limits, &[2, 2])?)
        .b_ub(&bounds_above[..])
        .call()?;
    let (x, slack) = (values(&result, "x"), values(&result, "slack"));

    println!("x {x:?} slack {slack:?}");
    assert!((x[0] - 3.0).abs() < 1e-6 && (x[1] - 1.0).abs() < 1e-6);
    assert!((cost[0] * x[0] + cost[1] * x[1] + 5.0).abs() < 1e-6);
    assert!(slack.iter().all(|s| s.abs() < 1e-6)); // both constraints are tight
    Ok(())
}
