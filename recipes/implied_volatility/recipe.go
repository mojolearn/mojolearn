// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors

// Price a row of options in closed form, then recover the volatility from each price.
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

// values is the float32 array an answer holds under name.
func values(answer mojolearn.Outputs, name string) []float32 {
	output, _ := answer.Get(name)
	array, ok := output.Array.(*mojolearn.Matrix[float32])
	if !ok {
		log.Fatalf("%s is a %T", name, output.Array)
	}
	return array.Data
}

func main() {
	strikes := mojolearn.Vector([]float64{80, 90, 100, 110, 120})
	volatility := mojolearn.Vector([]float64{0.28, 0.24, 0.20, 0.19, 0.21})
	// one value serves every option
	spot, years, rate := mojolearn.Vector([]float64{100}), mojolearn.Vector([]float64{1}), mojolearn.Vector([]float64{0.05})

	prices := values(must(mojolearn.McriskBlackScholes(spot, strikes, years, rate, volatility,
		mojolearn.McriskBlackScholesFlag("c"))), "price")
	implied := values(must(mojolearn.McriskImpliedVolatility(mojolearn.Vector(prices), spot, strikes, years, rate, nil,
		mojolearn.McriskImpliedVolatilityFlag("c"))), "volatility")

	fmt.Println("prices", prices, "implied", implied)
	if math.Abs(float64(prices[2])-10.4506) >= 1e-3 {
		log.Fatal("the price at the money is off")
	}
	for i, want := range volatility.Data {
		if math.Abs(float64(implied[i])-want) >= 1e-3 {
			log.Fatal("a volatility did not come back")
		}
	}
}
