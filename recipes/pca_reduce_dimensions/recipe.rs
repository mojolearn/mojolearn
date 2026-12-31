// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
//! Reduce four dependent columns to the two directions that hold their variance.
use mojolearn::{MatrixView, PCA};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 25 rows (a, b, a + b, a - b): two numbers decide all four
    let mut x = Vec::<f32>::new();
    for i in 0..25u8 {
        let (a, b) = (f32::from(i % 5) - 2.0, f32::from(i / 5) - 2.0);
        x.extend([a, b, a + b, a - b]);
    }
    let rows = MatrixView::new(&x, 25, 4)?;

    let mut pca = PCA::builder().n_components(2).build()?;
    pca.fit(rows)?;
    let z = pca.transform(rows)?;
    let explained: f32 = pca.explained_variance_ratio_()?.as_slice().iter().sum();
    let back = pca.inverse_transform(&z)?;

    println!("shape {} x {} explained variance {explained:.5}", z.rows(), z.cols());
    assert_eq!((z.rows(), z.cols()), (25, 2));
    assert!(explained > 0.999);
    assert!(back.as_slice().iter().zip(&x).all(|(got, want)| (got - want).abs() < 1e-3));
    Ok(())
}
