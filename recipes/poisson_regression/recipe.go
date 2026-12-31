// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors

// Fit a generalized linear model of rates: Poisson regression with a log link.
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
	// 25 rows of a grid, the rate exp(1 + 0.4 a - 0.3 b)
	x := mojolearn.NewMatrix[float32](25, 2)
	y := make([]float64, 25)
	for i := range y {
		a, b := float32(i%5)/2-1, float32(i/5)/2-1
		copy(x.Row(i), []float32{a, b})
		y[i] = math.Exp(1 + 0.4*float64(a) - 0.3*float64(b))
	}

	model := must(mojolearn.NewPoissonRegressor(mojolearn.PoissonRegressorParams{Alpha: mojolearn.Some(0.0)}))
	defer model.Release()
	if err := model.Fit(x, mojolearn.Vector(y)); err != nil {
		log.Fatal(err)
	}
	coef := must(model.Coef())
	intercept := must(model.Intercept())

	fmt.Println("coef", coef, "intercept", intercept)
	if math.Abs(float64(coef[0])-0.4) >= 0.01 || math.Abs(float64(coef[1])+0.3) >= 0.01 || math.Abs(intercept-1) >= 0.01 {
		log.Fatal("the fit is off")
	}
	for _, rate := range must(model.Predict(x)).Data {
		if rate <= 0 {
			log.Fatal("a rate is not positive")
		}
	}
}
