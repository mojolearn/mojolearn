// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
//! Price a row of options in closed form, then recover the volatility from each price.
use mojolearn::functions::mcrisk;
use mojolearn::{ArrayData, Outputs};

/// The float32 array an answer holds under `name`.
fn values(answer: &Outputs, name: &str) -> Vec<f32> {
    match answer.array(name).map(|a| a.data()) {
        Some(ArrayData::F32(v)) => v.clone(),
        other => panic!("{name} is {other:?}"),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let strikes = [80.0f64, 90.0, 100.0, 110.0, 120.0];
    let volatility = [0.28f64, 0.24, 0.20, 0.19, 0.21];
    let (spot, years, rate) = ([100.0f64], [1.0f64], [0.05f64]);     // one value serves every option

    let priced = mcrisk::black_scholes("c", &spot[..], &strikes[..], &years[..], &rate[..], &volatility[..]).call()?;
    let prices = values(&priced, "price");
    let found = mcrisk::implied_volatility(&prices, &spot[..], &strikes[..], &years[..], &rate[..], "c").call()?;
    let implied = values(&found, "volatility");

    println!("prices {prices:?} implied {implied:?}");
    assert!((prices[2] - 10.4506).abs() < 1e-3);
    assert!(implied.iter().zip(volatility).all(|(got, want)| (f64::from(*got) - want).abs() < 1e-3));
    Ok(())
}
