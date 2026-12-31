// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors

// Find the tones in a signal: its spectrum, then the peaks of the power.
package main

import (
	"fmt"
	"log"
	"math"

	"github.com/mojolearn/mojolearn/go/mojolearn"
)

func must[T any](v T, err error) T {
	if err != nil {
		log.Fatal(err)
	}
	return v
}

// values is the array of T an answer holds under name.
func values[T mojolearn.Number](answer mojolearn.Outputs, name string) []T {
	output, _ := answer.Get(name)
	array, ok := output.Array.(*mojolearn.Matrix[T])
	if !ok {
		log.Fatalf("%s is a %T", name, output.Array)
	}
	return array.Data
}

func main() {
	samples := make([]float32, 256)
	for i := range samples {
		t := float64(i) / 256
		samples[i] = float32(math.Sin(2*math.Pi*20*t) + 0.5*math.Sin(2*math.Pi*50*t))
	}

	spectrum := values[complex64](must(mojolearn.FftRfft(mojolearn.Vector(samples), nil)), "result")
	power := make([]float32, len(spectrum))
	for k, z := range spectrum {
		power[k] = real(z)*real(z) + imag(z)*imag(z)
	}
	found := must(mojolearn.SignalFindPeaks(mojolearn.Vector(power), mojolearn.SignalFindPeaksHeight(mojolearn.Float(100))))
	peaks, heights := values[int64](found, "peaks"), values[float64](found, "peak_heights")

	fmt.Println("tones at", peaks, "power", heights)
	if len(peaks) != 2 || peaks[0] != 20 || peaks[1] != 50 {
		log.Fatal("a tone is misplaced")
	}
	// by hand: a sine of amplitude a over 256 samples has the power (128 a)^2
	if math.Abs(heights[0]/16384-1) >= 1e-3 || math.Abs(heights[1]/4096-1) >= 1e-3 {
		log.Fatal("a power is off")
	}
}
