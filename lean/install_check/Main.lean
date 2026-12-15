/-
SPDX-License-Identifier: Apache-2.0

The Lean install check (tools/ops/install_checks.sh): the `Main` of a fresh Lake package that requires `mojolearn`
from the checkout's lean/ (as lean/README.md says: the release publishes no package to Reservoir yet), over the
release's core library (MOJOLEARN_LIB_DIR, opened at run time). One small fit and predict over the real library, the
same fit in every language's install check: KMeans with 2 clusters and seed 0 over the 6 rows below. It prints what
the library says it is (runtime_report: its version, vendor and schema hash), the column it runs on and the predicted
rows; it fails (an uncaught error, exit 1) when the prediction is not one label per row.
-/
import Mojolearn
open Mojolearn

def main : IO Unit := do
  let X := NDArray.ofFloatArray ⟨#[0, 0, 0, 1, 1, 0, 10, 10, 10, 11, 11, 10]⟩ #[6, 2]
  let model ← KMeans.new { nClusters := 2, randomState := 0 }
  model.fit X
  let labels ← model.predict X
  let rows := match labels with
    | .array a => a.shape.foldl (· * ·) 1
    | .integers v => v.size
    | .numbers v => v.size
    | _ => 0
  -- the core answers a JSON output as ONE TEXT value: printed as the text itself (`toString` of a Value renders a
  -- text with `repr`, whose escaped quotes would hide the version)
  let report ← runtimeReport
  let text := match report with
    | .text s => s
    | .texts a => String.join a.toList
    | v => s!"runtime_report's value is not text: {v}"
  IO.println s!"INSTALL_CHECK report {text}"
  IO.println s!"INSTALL_CHECK column {← Mojolearn.column}"
  IO.println s!"INSTALL_CHECK rows {rows}"
  if rows != 6 then
    throw <| IO.userError s!"INSTALL_CHECK error: {rows} predicted labels for 6 rows"
