// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors

// Check that a fit repeats to the bit: twice here, and from a saved file.
package main

import (
	"fmt"
	"log"
	"math"
	"os"
	"path/filepath"

	"github.com/mojolearn/mojolearn/go/mojolearn"
)

func must[T any](v T, err error) T {
	if err != nil {
		log.Fatal(err)
	}
	return v
}

func fit(x *mojolearn.Matrix[float32], y []float32) *mojolearn.GradientBoosting {
	model := must(mojolearn.NewGradientBoosting(mojolearn.GradientBoostingParams{
		Iterations: mojolearn.Some(20), Depth: mojolearn.Some(3), LearningRate: mojolearn.Some(0.2)}))
	if err := model.Fit(x, mojolearn.Vector(y)); err != nil {
		log.Fatal(err)
	}
	return model
}

func same(a, b []float32) bool {
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			return false
		}
	}
	return len(a) == len(b)
}

func main() {
	x := mojolearn.NewMatrix[float32](300, 4)
	y := make([]float32, 300)
	for i := range y {
		row := x.Row(i)
		for j := range row {
			row[j] = float32(i*(21+14*j)%101) / 101
		}
		y[i] = row[0] + 2*row[1]*row[2]
	}

	first, second := fit(x, y), fit(x, y)
	defer first.Release()
	defer second.Release()
	expected := must(first.Predict(x)).Data
	folder := must(os.MkdirTemp("", "same_bits"))
	path := filepath.Join(folder, "same_bits.model")
	if err := first.WriteFile(path); err != nil {
		log.Fatal(err)
	}
	loaded := must(mojolearn.LoadGradientBoostingFile(path))
	defer loaded.Release()
	if err := os.RemoveAll(folder); err != nil {
		log.Fatal(err)
	}

	digest := must(first.IdentityDigest())
	fmt.Printf("ran on %+v fitted digest %s\n", must(mojolearn.Column()), digest) // compare between machines
	if digest != must(second.IdentityDigest()) || !same(expected, must(second.Predict(x)).Data) {
		log.Fatal("the two fits differ")
	}
	if !same(expected, must(loaded.Predict(x)).Data) {
		log.Fatal("the loaded model predicts other bits")
	}
}
