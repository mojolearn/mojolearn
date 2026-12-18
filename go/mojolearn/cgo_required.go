//go:build !cgo

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors

// WITHOUT CGO THE PACKAGE CANNOT BE BUILT (hand-written). Every call goes to the Mojolearn core library through cgo
// (runtime.go), so with CGO_ENABLED=0 (the go command's default when no C compiler is found, and when cross-compiling)
// the files that import "C" are left out. This file is the one compiled instead: its first error names what is missing,
// in place of a list of undefined names. The file name sorts before every other file of the package, so its error is
// reported first.

package mojolearn

// The undefined name below is the message.
var _ = mojolearn_needs_cgo_set_CGO_ENABLED_1_and_install_a_C_compiler
