// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
//! Solve Poisson's equation, laplacian(u) = f, on a periodic square and compare with the exact answer.
use mojolearn::functions::pde;
use mojolearn::{ArrayData, ArrayRef};
use std::f64::consts::PI;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const SIDE: usize = 32;
    let at = |i: usize| i as f64 * 2.0 * PI / SIDE as f64;
    let exact: Vec<f64> = (0..SIDE * SIDE).map(|k| at(k / SIDE).sin() * (2.0 * at(k % SIDE)).cos()).collect();
    let source: Vec<f32> = exact.iter().map(|u| (-5.0 * u) as f32).collect(); // the laplacian of u: -(1 + 4) u

    let answer = pde::spectral_poisson(ArrayRef::new(&source, &[SIDE, SIDE])?).length(2.0 * PI).call()?;
    let field = answer.array("u").ok_or("no field")?;
    let ArrayData::F32(u) = field.data() else { return Err("the field is not float32".into()) };
    let error = u.iter().zip(&exact).map(|(got, want)| (f64::from(*got) - want).abs()).fold(0.0, f64::max);

    println!("shape {:?} largest error {error}", field.shape());
    assert_eq!(field.shape(), &[SIDE, SIDE][..]);
    assert!(error < 1e-4);
    Ok(())
}
