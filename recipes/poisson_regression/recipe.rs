// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
//! Fit a generalized linear model of rates: Poisson regression with a log link.
use mojolearn::{MatrixView, PoissonRegressor};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 25 rows of a grid, the rate exp(1 + 0.4 a - 0.3 b)
    let (mut x, mut y) = (Vec::<f32>::new(), Vec::<f32>::new());
    for i in 0..25u8 {
        let (a, b) = (f32::from(i % 5) / 2.0 - 1.0, f32::from(i / 5) / 2.0 - 1.0);
        x.extend([a, b]);
        y.push((1.0 + 0.4 * a - 0.3 * b).exp());
    }
    let rows = MatrixView::new(&x, 25, 2)?;

    let mut model = PoissonRegressor::builder().alpha(0.0).build()?;
    model.fit(rows, &y)?;
    let coef = model.coef_()?;
    let intercept = model.intercept_()?;
    let rates = model.predict(rows)?;

    println!("coef {:?} intercept {intercept:.3}", coef.as_slice());
    assert!((coef.as_slice()[0] - 0.4).abs() < 0.01 && (coef.as_slice()[1] + 0.3).abs() < 0.01);
    assert!((intercept - 1.0).abs() < 0.01);
    assert!(rates.as_slice().iter().all(|rate| *rate > 0.0));
    Ok(())
}
