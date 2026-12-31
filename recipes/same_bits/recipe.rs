// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
//! Check that a fit repeats to the bit: twice here, and from a saved file.
use mojolearn::{GradientBoosting, MatrixView};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (mut x, mut y) = (Vec::<f32>::new(), Vec::<f32>::new());
    for i in 0..300u32 {
        let row = [21, 35, 49, 63].map(|step| (i * step % 101) as f32 / 101.0);
        x.extend(row);
        y.push(row[0] + 2.0 * row[1] * row[2]);
    }
    let rows = MatrixView::new(&x, 300, 4)?;
    let fit = || -> mojolearn::Result<GradientBoosting> {
        let mut model =
            GradientBoosting::builder().iterations(Some(20)).depth(Some(3)).learning_rate(Some(0.2)).build()?;
        model.fit(rows, &y)?;
        Ok(model)
    };

    let (first, second) = (fit()?, fit()?);
    let expected = first.predict(rows)?;
    let path = std::env::temp_dir().join(format!("same_bits_{}.model", std::process::id()));
    first.save_to(&path)?;
    let loaded = GradientBoosting::load_from(&path, None)?;
    std::fs::remove_file(&path)?;

    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
    println!("ran on {:?} fitted digest {}", mojolearn::column()?, first.digest()?); // compare between machines
    assert_eq!(first.digest()?, second.digest()?);
    assert_eq!(bits(expected.as_slice()), bits(second.predict(rows)?.as_slice()));
    assert_eq!(bits(expected.as_slice()), bits(loaded.predict(rows)?.as_slice()));
    Ok(())
}
