// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors

// Reduce four dependent columns to the two directions that hold their variance.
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

func main() {
	// 25 rows (a, b, a + b, a - b): two numbers decide all four
	x := mojolearn.NewMatrix[float32](25, 4)
	for i := 0; i < 25; i++ {
		a, b := float32(i%5-2), float32(i/5-2)
		copy(x.Row(i), []float32{a, b, a + b, a - b})
	}

	pca := must(mojolearn.NewPCA(mojolearn.PCAParams{NComponents: mojolearn.Some(mojolearn.Int(2))}))
	defer pca.Release()
	if err := pca.Fit(x); err != nil {
		log.Fatal(err)
	}
	z := must(pca.Transform(x))
	var explained float32
	for _, r := range must(pca.ExplainedVarianceRatio()) {
		explained += r
	}
	back := must(pca.InverseTransform(z))

	fmt.Println("shape", z.Rows, "x", z.Cols, "explained variance", explained)
	if z.Rows != 25 || z.Cols != 2 || explained <= 0.999 {
		log.Fatal("variance was lost")
	}
	for k, want := range x.Data {
		if math.Abs(float64(back.Data[k]-want)) >= 1e-3 {
			log.Fatal("a row did not come back")
		}
	}
}
