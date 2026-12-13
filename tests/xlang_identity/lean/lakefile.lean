/-
SPDX-License-Identifier: Apache-2.0

The Lean runner of the cross-language identity cases (tests/xlang_identity/lean/Main.lean), over the adapter's Lake
package in the repository (lean/). Built and run by tools/ops/xlang_identity.py (`--langs lean`).
-/
import Lake
open Lake DSL

package xlang_lean where
  moreLinkArgs := #["-ldl", "-lpthread"]

require mojolearn from ".." / ".." / ".." / "lean"

@[default_target]
lean_exe xlang_lean where
  root := `Main
