// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
//! Find the tones in a signal: its spectrum, then the peaks of the power.
use mojolearn::functions::{fft, signal};
use mojolearn::ArrayData;
use std::f32::consts::PI;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let samples: Vec<f32> = (0..256u16)
        .map(|i| f32::from(i) / 256.0)
        .map(|t| (2.0 * PI * 20.0 * t).sin() + 0.5 * (2.0 * PI * 50.0 * t).sin())
        .collect();

    let answer = fft::rfft(&samples).call()?;
    let spectrum = answer.array("result").and_then(|a| a.complex64()).ok_or("the spectrum is not complex64")?;
    let power: Vec<f32> = spectrum.iter().map(|[re, im]| re * re + im * im).collect();

    let found = signal::find_peaks(&power).height(100.0).call()?;
    let (Some(ArrayData::I64(peaks)), Some(ArrayData::F64(heights))) =
        (found.array("peaks").map(|a| a.data()), found.array("peak_heights").map(|a| a.data()))
    else {
        return Err("the peaks are of another type".into());
    };

    println!("tones at {peaks:?} power {heights:?}");
    assert_eq!(peaks, &[20, 50]);
    // by hand: a sine of amplitude a over 256 samples has the power (128 a)^2
    assert!((heights[0] / 16384.0 - 1.0).abs() < 1e-3 && (heights[1] / 4096.0 - 1.0).abs() < 1e-3);
    Ok(())
}
