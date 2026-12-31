// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
//! Find three clusters with k-means and check their centers.
use mojolearn::{KMeans, MatrixView};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // nine points around each of three centers
    let truth = [[0.0f32, 0.0], [5.0, 5.0], [10.0, 0.0]];
    let mut x = Vec::<f32>::new();
    for center in truth {
        for dx in [-0.1f32, 0.0, 0.1] {
            for dy in [-0.1f32, 0.0, 0.1] {
                x.extend([center[0] + dx, center[1] + dy]);
            }
        }
    }
    let rows = MatrixView::new(&x, 27, 2)?;

    let mut model = KMeans::builder().n_clusters(3).n_init(5).random_state(7).build()?;
    model.fit(rows)?;
    let labels = model.predict(rows)?;
    let fitted = model.cluster_centers_()?;
    let mut centers: Vec<&[f32]> = fitted.as_slice().chunks(2).collect();
    centers.sort_by(|a, b| a[0].total_cmp(&b[0]));

    println!("centers {centers:?} digest {}", model.digest()?);
    for (got, want) in centers.iter().zip(truth) {
        assert!((got[0] - want[0]).abs() < 0.01 && (got[1] - want[1]).abs() < 0.01);
    }
    for group in labels.as_slice().chunks(9) {
        assert!(group.iter().all(|label| *label == group[0]));
    }
    Ok(())
}
