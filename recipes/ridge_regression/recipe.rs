// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
//! Fit a ridge regression and recover the coefficients that made the data.
use mojolearn::{MatrixView, Ridge};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 125 rows of a 5 x 5 x 5 grid, y = 2 a - b + 0.5 c + 3
    let (mut x, mut y) = (Vec::<f32>::new(), Vec::<f32>::new());
    for i in 0..125u8 {
        let (a, b, c) = (f32::from(i % 5), f32::from(i / 5 % 5), f32::from(i / 25));
        x.extend([a, b, c]);
        y.push(2.0 * a - b + 0.5 * c + 3.0);
    }
    let rows = MatrixView::new(&x, 125, 3)?;

    let mut model = Ridge::builder().alpha(0.1).build()?;
    model.fit(rows, &y)?;
    let coef = model.coef_()?;
    let intercept = model.intercept_()?.as_slice()[0];
    let r2 = model.score(rows, &y)?;

    println!("coef {:?} intercept {intercept:.3} R2 {r2:.4}", coef.as_slice());
    for (got, want) in coef.as_slice().iter().zip([2.0f32, -1.0, 0.5]) {
        assert!((got - want).abs() < 0.01);
    }
    assert!((intercept - 3.0).abs() < 0.01);
    assert!(r2 > 0.999);
    Ok(())
}
